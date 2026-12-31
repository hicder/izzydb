//! Columnar block filter evaluation.

use std::ops::Range;
use std::sync::Arc;

use roaring::RoaringBitmap;

use izzydb_core::config::{AttrId, RowId, SegmentId, for_each_set_bit_256};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::filter::Filter;
use izzydb_core::schema::{AttributeType, CollectionSchema, ScalarValue};
use izzydb_storage::column::simd::{self as column_simd, ColumnSimdTier};
use izzydb_storage::column::{
    CmpOp, ColumnBlockView, ColumnDict, ColumnFsstTable, DictBlockCodes, IntBlockValues,
    UintBlockValues,
};
use izzydb_storage::Storage;

use crate::columns::force_row_fallback_enabled;

/// A filter compiled for direct evaluation against `cf_columns` blocks.
///
/// Attribute names are resolved to dense `attr_slot` indices once, and scalar operands are
/// normalized to typed Rust primitives, so per-row evaluation performs no name lookup,
/// `HashMap` probe, or `ScalarValue` allocation.
///
/// ```text
/// Filter::Lt("score".into(), 60.0.into())
///   -> ColumnPredicate::Cmp(0, CmpOp::Lt, ColRhs::Float(60.0))
/// ```
pub(crate) struct CompiledColumnFilter {
    /// Dense attribute slots referenced by `predicate`, in ascending `AttrId` order.
    attrs: Vec<AttrId>,
    /// Predicate tree indexing into `attrs`.
    predicate: ColumnPredicate,
    /// Parallel to `attrs`: whether each schema attribute is dictionary-enabled.
    dict_attrs: Vec<bool>,
    /// Parallel to `attrs`: whether each schema attribute is FSST-enabled.
    fsst_attrs: Vec<bool>,
    /// Runtime-detected SIMD kernel tier captured once at compile time.
    simd_tier: ColumnSimdTier,
}

impl CompiledColumnFilter {
    /// Compile `filter` against `schema`, returning `None` when the filter is not a pure
    /// columnar scalar predicate or row fallback is forced.
    pub(crate) fn compile(schema: &CollectionSchema, filter: &Filter) -> Option<Self> {
        if force_row_fallback_enabled() || !filter_is_columnar_scalar_only(schema, filter) {
            return None;
        }
        let mut attrs = Vec::new();
        collect_filter_attr_ids(schema, filter, &mut attrs);
        attrs.sort_unstable();
        if attrs.is_empty() {
            return None;
        }
        let dict_attrs: Vec<bool> = attrs
            .iter()
            .map(|&id| schema.get_by_id(id).is_some_and(|e| e.dictionary))
            .collect();
        let fsst_attrs: Vec<bool> = attrs
            .iter()
            .map(|&id| schema.get_by_id(id).is_some_and(|e| e.fsst))
            .collect();
        let predicate = compile_predicate(schema, &attrs, filter);
        Some(Self {
            attrs,
            predicate,
            dict_attrs,
            fsst_attrs,
            simd_tier: ColumnSimdTier::detect(),
        })
    }

    #[inline]
    fn attrs(&self) -> &[AttrId] {
        &self.attrs
    }
}

/// Query-local column filter that batches `cf_columns` lookups for sorted candidate rows.
///
/// ```text
/// let filter = ColumnFilter::new(&schema, &Filter::Gte("score", 60.0.into())).unwrap();
/// let hits = filter.match_candidates(&storage, |seg| columnized.contains(seg), &sorted_rows)?;
/// ```
pub(crate) struct ColumnFilter<'a> {
    /// Compiled predicate evaluated against `cf_columns` blocks.
    compiled: CompiledColumnFilter,
    /// Original filter kept for diagnostics and future fallback decisions.
    _filter: &'a Filter,
}

impl<'a> ColumnFilter<'a> {
    pub(crate) fn new(schema: &'a CollectionSchema, filter: &'a Filter) -> Option<Self> {
        Some(Self {
            compiled: CompiledColumnFilter::compile(schema, filter)?,
            _filter: filter,
        })
    }

    pub(crate) fn attrs(&self) -> &[AttrId] {
        self.compiled.attrs()
    }

    /// Evaluate candidates sorted by RowId, reading columns only from the segments the plan
    /// says have them. Missing results need row-store verification.
    pub(crate) fn match_candidates(
        &self,
        storage: &Storage,
        has_columns: impl Fn(SegmentId) -> bool,
        rows: &[RowId],
    ) -> Result<Option<Vec<Option<bool>>>> {
        let mut blocks: Vec<(SegmentId, u32, Range<usize>)> = Vec::new();
        let mut column_rows = 0;
        let mut offset = 0;
        for segment_rows in rows.chunk_by(|a, b| a.seg() == b.seg()) {
            let seg = segment_rows[0].seg();
            let mut start = offset;
            offset += segment_rows.len();
            if !has_columns(seg) {
                continue;
            }
            column_rows += segment_rows.len();
            for block_rows in segment_rows.chunk_by(|a, b| a.block_idx() == b.block_idx()) {
                let end = start + block_rows.len();
                blocks.push((seg, block_rows[0].block_idx(), start..end));
                start = end;
            }
        }

        // One row lookup supplies all attributes. Compare logical key counts before choosing columns.
        let attrs = self.attrs();
        let key_count = blocks.len() * attrs.len();
        if key_count == 0 || key_count > column_rows {
            return Ok(None);
        }
        // Emit keys in sorted `(seg, attr, block)` order so RocksDB uses its sorted multi-get path.
        let mut keys: Vec<(SegmentId, AttrId, u32)> = Vec::with_capacity(key_count);
        let single_attr = attrs.len() == 1;
        let mut slice_indices = if single_attr {
            Vec::new()
        } else {
            vec![0usize; key_count]
        };
        if single_attr {
            let attr = attrs[0];
            for &(seg, block, _) in &blocks {
                keys.push((seg, attr, block));
            }
        } else {
            let mut seg_start = 0usize;
            while seg_start < blocks.len() {
                let seg = blocks[seg_start].0;
                let mut seg_end = seg_start + 1;
                while seg_end < blocks.len() && blocks[seg_end].0 == seg {
                    seg_end += 1;
                }
                for (ai, &attr) in attrs.iter().enumerate() {
                    for (bi, &(block_seg, block_idx, _)) in blocks
                        .iter()
                        .enumerate()
                        .take(seg_end)
                        .skip(seg_start)
                    {
                        debug_assert_eq!(block_seg, seg);
                        let idx = bi * attrs.len() + ai;
                        slice_indices[idx] = keys.len();
                        keys.push((seg, attr, block_idx));
                    }
                }
                seg_start = seg_end;
            }
        }
        let slices = storage.multi_get_column_blocks_pinned(&keys, true)?;
        let mut matches = vec![None; rows.len()];
        let mut views: Vec<Option<ColumnBlockView<'_>>> = vec![None; attrs.len()];
        let mut dicts: Vec<Option<Arc<ColumnDict>>> = vec![None; attrs.len()];
        let mut fssts: Vec<Option<Arc<ColumnFsstTable>>> = vec![None; attrs.len()];
        let mut block_idx = 0usize;
        while block_idx < blocks.len() {
            let (seg, block, _) = blocks[block_idx];
            let chunk = block >> 8;
            let mut chunk_end = block_idx + 1;
            while chunk_end < blocks.len()
                && blocks[chunk_end].0 == seg
                && (blocks[chunk_end].1 >> 8) == chunk
            {
                chunk_end += 1;
            }
            for (ai, &attr) in attrs.iter().enumerate() {
                if self.compiled.dict_attrs[ai] {
                    dicts[ai] = storage.get_column_dict(seg, attr, chunk)?;
                } else {
                    dicts[ai] = None;
                }
                if self.compiled.fsst_attrs[ai] {
                    fssts[ai] = storage.get_column_fsst(seg, attr, chunk)?;
                } else {
                    fssts[ai] = None;
                }
            }
            let resolved = self.compiled.predicate.resolve(&dicts, &fssts);
            for (bi, (_, _, indices)) in blocks
                .iter()
                .enumerate()
                .take(chunk_end)
                .skip(block_idx)
            {
                let slice_start = bi * attrs.len();
                for (ai, view) in views.iter_mut().enumerate() {
                    let slice = if single_attr {
                        &slices[bi]
                    } else {
                        &slices[slice_indices[slice_start + ai]]
                    };
                    *view = slice
                        .as_ref()
                        .map(|s| ColumnBlockView::parse(s))
                        .transpose()?;
                }
                ensure_dicts_present(&views, &dicts)?;
                ensure_fssts_present(&views, &fssts)?;
                let mut mask = [0u64; 4];
                for i in indices.clone() {
                    let s = rows[i].slot() as usize;
                    mask[s >> 6] |= 1u64 << (s & 63);
                }
                let matched =
                    resolved.eval_block_mask(&views, mask, self.compiled.simd_tier)?;
                for i in indices.clone() {
                    let s = rows[i].slot() as usize;
                    matches[i] = Some(((matched[s >> 6] >> (s & 63)) & 1) != 0);
                }
            }
            block_idx = chunk_end;
        }
        Ok(Some(matches))
    }
}

/// Build a dense code bitset of `len` dictionary codes.
fn code_bitset(len: usize, codes: impl IntoIterator<Item = u32>) -> Vec<u64> {
    let mut bits = vec![0u64; len.div_ceil(64)];
    for code in codes {
        let idx = code as usize;
        if idx < len {
            bits[idx >> 6] |= 1u64 << (idx & 63);
        }
    }
    bits
}

/// Pre-normalized right-hand side of a compiled column predicate.
#[derive(Debug, Clone, PartialEq)]
enum ColRhs {
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
    Str(Vec<u8>),
}

/// A predicate referencing dense attribute slots and pre-normalized operands.
#[derive(Debug, Clone)]
enum ColumnPredicate {
    True,
    False,
    And(Vec<Self>),
    Or(Vec<Self>),
    Not(Box<Self>),
    IsNull(usize),
    IsNotNull(usize),
    Eq(usize, ColRhs),
    NotEq(usize, ColRhs),
    In(usize, Vec<ColRhs>),
    Cmp(usize, CmpOp, ColRhs),
}

impl ColumnPredicate {
    /// Pre-resolve string leaves against the current chunk dictionaries, borrowing operands and
    /// precomputing matching-code bitsets where per-row lookups would otherwise be needed.
    fn resolve<'p, 'd>(
        &'p self,
        dicts: &'d [Option<Arc<ColumnDict>>],
        fssts: &'d [Option<Arc<ColumnFsstTable>>],
    ) -> ResolvedPredicate<'p, 'd> {
        match self {
            Self::True => ResolvedPredicate::True,
            Self::False => ResolvedPredicate::False,
            Self::And(children) => ResolvedPredicate::And(
                children.iter().map(|c| c.resolve(dicts, fssts)).collect(),
            ),
            Self::Or(children) => ResolvedPredicate::Or(
                children.iter().map(|c| c.resolve(dicts, fssts)).collect(),
            ),
            Self::Not(child) => ResolvedPredicate::Not(Box::new(child.resolve(dicts, fssts))),
            Self::IsNull(idx) => ResolvedPredicate::IsNull(*idx),
            Self::IsNotNull(idx) => ResolvedPredicate::IsNotNull(*idx),
            Self::Eq(idx, ColRhs::Str(raw)) => {
                let dict = dict_ref(dicts, *idx);
                let code = dict.and_then(|d| d.find_eq(raw));
                let fsst = fsst_ref(fssts, *idx);
                ResolvedPredicate::EqStr(
                    *idx,
                    StrResolved {
                        raw: raw.as_slice(),
                        code,
                        dict,
                        fsst,
                        compressed: fsst.map(|t| t.compress(raw)),
                    },
                )
            }
            Self::Eq(idx, rhs) => ResolvedPredicate::EqPlain(*idx, rhs),
            Self::NotEq(idx, ColRhs::Str(raw)) => {
                let dict = dict_ref(dicts, *idx);
                let code = dict.and_then(|d| d.find_eq(raw));
                let fsst = fsst_ref(fssts, *idx);
                ResolvedPredicate::NotEqStr(
                    *idx,
                    StrResolved {
                        raw: raw.as_slice(),
                        code,
                        dict,
                        fsst,
                        compressed: fsst.map(|t| t.compress(raw)),
                    },
                )
            }
            Self::NotEq(idx, rhs) => ResolvedPredicate::NotEqPlain(*idx, rhs),
            Self::In(idx, vals) => {
                if vals.iter().all(|v| matches!(v, ColRhs::Str(_))) {
                    let raw: Vec<&'p [u8]> = vals
                        .iter()
                        .filter_map(|v| match v {
                            ColRhs::Str(s) => Some(s.as_slice()),
                            _ => None,
                        })
                        .collect();
                    let fsst = fsst_ref(fssts, *idx);
                    // Compress each literal once per chunk for FSST equality pushdown.
                    let compressed: Vec<Vec<u8>> = fsst
                        .map(|t| raw.iter().map(|r| t.compress(r)).collect())
                        .unwrap_or_default();
                    if let Some(dict) = dict_ref(dicts, *idx) {
                        let mut codes: Vec<u32> = raw
                            .iter()
                            .filter_map(|r| dict.find_eq(r))
                            .collect();
                        codes.sort_unstable();
                        codes.dedup();
                        let bitset = (codes.len() > 4).then(|| code_bitset(dict.len(), codes.iter().copied()));
                        ResolvedPredicate::InStr(
                            *idx,
                            StrInResolved {
                                raw,
                                codes,
                                bitset,
                                dict: Some(dict),
                                dict_len: dict.len(),
                                fsst,
                                compressed,
                            },
                        )
                    } else if fsst.is_some() {
                        ResolvedPredicate::InStr(
                            *idx,
                            StrInResolved {
                                raw,
                                codes: Vec::new(),
                                bitset: None,
                                dict: None,
                                dict_len: 0,
                                fsst,
                                compressed,
                            },
                        )
                    } else {
                        ResolvedPredicate::InPlain(*idx, vals)
                    }
                } else {
                    ResolvedPredicate::InPlain(*idx, vals)
                }
            }
            Self::Cmp(idx, op, ColRhs::Str(raw)) => {
                let dict = dict_ref(dicts, *idx);
                let range = dict.and_then(|d| d.range_bounds(*op, raw));
                let code_mask = if range.is_none() {
                    dict.map(|d| {
                        let mut mask = vec![0u64; d.len().div_ceil(64)];
                        for code in 0..d.len() as u32 {
                            if let Some(entry) = d.get(code)
                                && cmp_matches(entry.cmp(raw.as_slice()), *op)
                            {
                                let idx = code as usize;
                                mask[idx >> 6] |= 1u64 << (idx & 63);
                            }
                        }
                        mask
                    })
                } else {
                    None
                };
                ResolvedPredicate::CmpStr(
                    *idx,
                    StrCmpResolved {
                        raw: raw.as_slice(),
                        op: *op,
                        range,
                        dict,
                        code_mask,
                        dict_len: dict.map_or(0, ColumnDict::len),
                        fsst: fsst_ref(fssts, *idx),
                    },
                )
            }
            Self::Cmp(idx, op, rhs) => ResolvedPredicate::CmpPlain(*idx, *op, rhs),
        }
    }
}

struct StrResolved<'p, 'd> {
    raw: &'p [u8],
    code: Option<u32>,
    dict: Option<&'d ColumnDict>,
    /// Chunk FSST table, when the attribute is FSST-enabled.
    fsst: Option<&'d ColumnFsstTable>,
    /// `raw` compressed once with `fsst` for zero-decompression equality checks.
    compressed: Option<Vec<u8>>,
}

struct StrInResolved<'p, 'd> {
    raw: Vec<&'p [u8]>,
    codes: Vec<u32>,
    bitset: Option<Vec<u64>>,
    dict: Option<&'d ColumnDict>,
    dict_len: usize,
    /// Chunk FSST table, when the attribute is FSST-enabled.
    fsst: Option<&'d ColumnFsstTable>,
    /// Each literal in `raw` compressed once with `fsst` (parallel to `raw`).
    compressed: Vec<Vec<u8>>,
}

struct StrCmpResolved<'p, 'd> {
    raw: &'p [u8],
    op: CmpOp,
    range: Option<Range<u32>>,
    dict: Option<&'d ColumnDict>,
    code_mask: Option<Vec<u64>>,
    dict_len: usize,
    /// Chunk FSST table used to decode candidate slots for range comparisons.
    fsst: Option<&'d ColumnFsstTable>,
}

enum ResolvedPredicate<'p, 'd> {
    True,
    False,
    And(Vec<Self>),
    Or(Vec<Self>),
    Not(Box<Self>),
    IsNull(usize),
    IsNotNull(usize),
    EqPlain(usize, &'p ColRhs),
    NotEqPlain(usize, &'p ColRhs),
    EqStr(usize, StrResolved<'p, 'd>),
    NotEqStr(usize, StrResolved<'p, 'd>),
    InPlain(usize, &'p [ColRhs]),
    InStr(usize, StrInResolved<'p, 'd>),
    CmpPlain(usize, CmpOp, &'p ColRhs),
    CmpStr(usize, StrCmpResolved<'p, 'd>),
}

#[inline]
fn read_code<const W: usize>(bytes: &[u8], idx: usize) -> u32 {
    if W == 1 {
        bytes[idx] as u32
    } else if W == 2 {
        let off = idx * 2;
        u16::from_le_bytes([bytes[off], bytes[off + 1]]) as u32
    } else {
        let off = idx * 4;
        u32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ])
    }
}

fn eval_code_width<const W: usize>(
    bytes: &[u8],
    active: [u64; 4],
    matches: &impl Fn(u32) -> bool,
) -> [u64; 4] {
    let mut out = [0u64; 4];
    for (word, &a) in active.iter().enumerate() {
        if a == 0 {
            continue;
        }
        let base = word * 64;
        let mut m = 0u64;
        if a.count_ones() >= 16 {
            for i in 0..64 {
                if matches(read_code::<W>(bytes, base + i)) {
                    m |= 1u64 << i;
                }
            }
        } else {
            let mut bits = a;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if matches(read_code::<W>(bytes, base + bit)) {
                    m |= 1u64 << bit;
                }
            }
        }
        out[word] = m & a;
    }
    out
}

/// Evaluate `matches` over the present candidate slots of a dictionary-coded block.
fn eval_dict_codes_mask(
    codes: DictBlockCodes<'_>,
    view: &ColumnBlockView<'_>,
    cand: [u64; 4],
    matches: impl Fn(u32) -> bool,
) -> [u64; 4] {
    let present = view.present_mask();
    let active = [
        present[0] & cand[0],
        present[1] & cand[1],
        present[2] & cand[2],
        present[3] & cand[3],
    ];
    if active == [0; 4] {
        return [0; 4];
    }
    match codes {
        DictBlockCodes::Empty => [0; 4],
        DictBlockCodes::Const(code) => {
            if matches(code) {
                active
            } else {
                [0; 4]
            }
        }
        DictBlockCodes::U8(bytes) => eval_code_width::<1>(bytes, active, &matches),
        DictBlockCodes::U16(bytes) => eval_code_width::<2>(bytes, active, &matches),
        DictBlockCodes::U32(bytes) => eval_code_width::<4>(bytes, active, &matches),
    }
}

#[inline]
fn mask_not(mask: [u64; 4], cand: [u64; 4]) -> [u64; 4] {
    [
        !mask[0] & cand[0],
        !mask[1] & cand[1],
        !mask[2] & cand[2],
        !mask[3] & cand[3],
    ]
}

#[inline]
fn bit_test(bits: &[u64], code: u32, len: usize) -> bool {
    let idx = code as usize;
    idx < len && ((bits[idx >> 6] >> (idx & 63)) & 1) != 0
}

fn eval_slot_mask(cand: [u64; 4], mut f: impl FnMut(u8) -> bool) -> [u64; 4] {
    let mut out = [0u64; 4];
    for_each_set_bit_256(&cand, |slot| {
        if f(slot) {
            let s = slot as usize;
            out[s >> 6] |= 1u64 << (s & 63);
        }
    });
    out
}

#[inline]
fn active_mask(view: &ColumnBlockView<'_>, cand: [u64; 4]) -> [u64; 4] {
    let p = view.present_mask();
    [
        p[0] & cand[0],
        p[1] & cand[1],
        p[2] & cand[2],
        p[3] & cand[3],
    ]
}

/// Where a comparison operand falls relative to a frame-of-reference block's encoded range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ForTarget {
    /// Operand is strictly below the block base, so every stored value is greater.
    Below,
    /// Operand is strictly above the largest representable delta, so every value is smaller.
    Above,
    /// Operand lies inside the encoded range; the payload is this unsigned delta.
    Delta(u64),
}

#[inline]
fn signed_for_target(base: i64, width_max: u64, value: i64) -> ForTarget {
    let base_i = base as i128;
    let value_i = value as i128;
    if value_i < base_i {
        ForTarget::Below
    } else if value_i > base_i + width_max as i128 {
        ForTarget::Above
    } else {
        ForTarget::Delta((value_i - base_i) as u64)
    }
}

#[inline]
fn unsigned_for_target(base: u64, width_max: u64, value: u64) -> ForTarget {
    let base_i = base as u128;
    let value_i = value as u128;
    if value_i < base_i {
        ForTarget::Below
    } else if value_i > base_i + width_max as u128 {
        ForTarget::Above
    } else {
        ForTarget::Delta((value_i - base_i) as u64)
    }
}

#[inline]
fn int_for_no_wrap(base: i64, width_max: u64) -> bool {
    (base as i128) + (width_max as i128) <= i64::MAX as i128
}

#[inline]
fn uint_for_no_wrap(base: u64, width_max: u64) -> bool {
    (base as u128) + (width_max as u128) <= u64::MAX as u128
}

#[inline]
fn for_cmp_short(target: ForTarget, op: CmpOp) -> Option<bool> {
    match target {
        ForTarget::Below => Some(matches!(op, CmpOp::Gt | CmpOp::Gte)),
        ForTarget::Above => Some(matches!(op, CmpOp::Lt | CmpOp::Lte)),
        ForTarget::Delta(_) => None,
    }
}

#[inline]
fn rhs_eq_view(view: &ColumnBlockView<'_>, slot: u8, rhs: &ColRhs) -> bool {
    match rhs {
        ColRhs::Bool(r) => view.get_bool(slot) == Some(*r),
        ColRhs::Int(r) => view.get_i64(slot) == Some(*r),
        ColRhs::Uint(r) => view.get_u64(slot) == Some(*r),
        ColRhs::Float(r) => view
            .get_f64(slot)
            .is_some_and(|v| !v.is_nan() && !r.is_nan() && v == *r),
        ColRhs::Str(r) => !view.is_fsst() && view.get_str(slot) == Some(r.as_slice()),
    }
}

fn eval_plain_in_scalar(
    view: Option<&ColumnBlockView<'_>>,
    vals: &[ColRhs],
    cand: [u64; 4],
) -> [u64; 4] {
    let Some(view) = view else {
        return [0; 4];
    };
    eval_slot_mask(cand, |slot| {
        vals.iter().any(|rhs| rhs_eq_view(view, slot, rhs))
    })
}

fn eval_int_eq(
    view: &ColumnBlockView<'_>,
    value: i64,
    cand: [u64; 4],
    tier: ColumnSimdTier,
) -> [u64; 4] {
    let Some(values) = view.int_values() else {
        return [0; 4];
    };
    let active = active_mask(view, cand);
    if active == [0; 4] {
        return [0; 4];
    }
    match values {
        IntBlockValues::Empty => [0; 4],
        IntBlockValues::Const(base) => {
            if base == value {
                active
            } else {
                [0; 4]
            }
        }
        IntBlockValues::ForU8 { base, deltas } => {
            if !int_for_no_wrap(base, u8::MAX as u64) {
                return eval_slot_mask(cand, |slot| view.get_i64(slot) == Some(value));
            }
            match signed_for_target(base, u8::MAX as u64, value) {
                ForTarget::Delta(d) => column_simd::eq_u8(tier, deltas, active, d as u8),
                _ => [0; 4],
            }
        }
        IntBlockValues::ForU16 { base, deltas } => {
            if !int_for_no_wrap(base, u16::MAX as u64) {
                return eval_slot_mask(cand, |slot| view.get_i64(slot) == Some(value));
            }
            match signed_for_target(base, u16::MAX as u64, value) {
                ForTarget::Delta(d) => column_simd::eq_u16(tier, deltas, active, d as u16),
                _ => [0; 4],
            }
        }
        IntBlockValues::ForU32 { base, deltas } => {
            if !int_for_no_wrap(base, u32::MAX as u64) {
                return eval_slot_mask(cand, |slot| view.get_i64(slot) == Some(value));
            }
            match signed_for_target(base, u32::MAX as u64, value) {
                ForTarget::Delta(d) => column_simd::eq_u32(tier, deltas, active, d as u32),
                _ => [0; 4],
            }
        }
        IntBlockValues::Full(bytes) => column_simd::eq_i64(tier, bytes, active, value),
    }
}

fn eval_int_cmp(
    view: &ColumnBlockView<'_>,
    value: i64,
    op: CmpOp,
    cand: [u64; 4],
    tier: ColumnSimdTier,
) -> [u64; 4] {
    let Some(values) = view.int_values() else {
        return [0; 4];
    };
    let active = active_mask(view, cand);
    if active == [0; 4] {
        return [0; 4];
    }
    match values {
        IntBlockValues::Empty => [0; 4],
        IntBlockValues::Const(base) => {
            if cmp_matches(base.cmp(&value), op) {
                active
            } else {
                [0; 4]
            }
        }
        IntBlockValues::ForU8 { base, deltas } => {
            if !int_for_no_wrap(base, u8::MAX as u64) {
                return eval_slot_mask(cand, |slot| {
                    view.get_i64(slot)
                        .is_some_and(|v| cmp_matches(v.cmp(&value), op))
                });
            }
            match signed_for_target(base, u8::MAX as u64, value) {
                ForTarget::Delta(d) => {
                    column_simd::cmp_u8(tier, deltas, active, op, d as u8)
                }
                target => {
                    let known = for_cmp_short(target, op).unwrap_or(false);
                    if known { active } else { [0; 4] }
                }
            }
        }
        IntBlockValues::ForU16 { base, deltas } => {
            if !int_for_no_wrap(base, u16::MAX as u64) {
                return eval_slot_mask(cand, |slot| {
                    view.get_i64(slot)
                        .is_some_and(|v| cmp_matches(v.cmp(&value), op))
                });
            }
            match signed_for_target(base, u16::MAX as u64, value) {
                ForTarget::Delta(d) => {
                    column_simd::cmp_u16(tier, deltas, active, op, d as u16)
                }
                target => {
                    let known = for_cmp_short(target, op).unwrap_or(false);
                    if known { active } else { [0; 4] }
                }
            }
        }
        IntBlockValues::ForU32 { base, deltas } => {
            if !int_for_no_wrap(base, u32::MAX as u64) {
                return eval_slot_mask(cand, |slot| {
                    view.get_i64(slot)
                        .is_some_and(|v| cmp_matches(v.cmp(&value), op))
                });
            }
            match signed_for_target(base, u32::MAX as u64, value) {
                ForTarget::Delta(d) => {
                    column_simd::cmp_u32(tier, deltas, active, op, d as u32)
                }
                target => {
                    let known = for_cmp_short(target, op).unwrap_or(false);
                    if known { active } else { [0; 4] }
                }
            }
        }
        IntBlockValues::Full(bytes) => column_simd::cmp_i64(tier, bytes, active, op, value),
    }
}

fn eval_int_in(
    view: &ColumnBlockView<'_>,
    vals: &[ColRhs],
    cand: [u64; 4],
    tier: ColumnSimdTier,
) -> [u64; 4] {
    let Some(values) = view.int_values() else {
        return [0; 4];
    };
    let active = active_mask(view, cand);
    if active == [0; 4] {
        return [0; 4];
    }
    match values {
        IntBlockValues::Empty => [0; 4],
        IntBlockValues::Const(base) => {
            if vals
                .iter()
                .any(|rhs| matches!(rhs, ColRhs::Int(v) if *v == base))
            {
                active
            } else {
                [0; 4]
            }
        }
        IntBlockValues::ForU8 { base, deltas } => {
            if !int_for_no_wrap(base, u8::MAX as u64) {
                return eval_plain_in_scalar(Some(view), vals, cand);
            }
            let mut small = [0u8; 8];
            let mut small_len = 0usize;
            let mut big = false;
            let mut lut = [0u64; 4];
            let mut any = false;
            for rhs in vals {
                let ColRhs::Int(v) = rhs else { continue };
                let ForTarget::Delta(d) = signed_for_target(base, u8::MAX as u64, *v) else {
                    continue;
                };
                let d = d as u8;
                let word = (d >> 6) as usize;
                let bit = 1u64 << (d & 63);
                if lut[word] & bit != 0 {
                    continue;
                }
                lut[word] |= bit;
                any = true;
                if !big {
                    if small_len < small.len() {
                        small[small_len] = d;
                        small_len += 1;
                    } else {
                        big = true;
                    }
                }
            }
            if !any {
                return [0; 4];
            }
            if !big {
                return column_simd::in_u8(tier, deltas, active, &small[..small_len]);
            }
            let mut out = [0u64; 4];
            for_each_set_bit_256(&active, |slot| {
                let d = deltas[slot as usize] as usize;
                if (lut[d >> 6] >> (d & 63)) & 1 != 0 {
                    let s = slot as usize;
                    out[s >> 6] |= 1u64 << (s & 63);
                }
            });
            out
        }
        IntBlockValues::ForU16 { base, deltas } => {
            if !int_for_no_wrap(base, u16::MAX as u64) {
                return eval_plain_in_scalar(Some(view), vals, cand);
            }
            let mut small = [0u16; 8];
            let mut small_len = 0usize;
            let mut big = false;
            for rhs in vals {
                let ColRhs::Int(v) = rhs else { continue };
                let ForTarget::Delta(d) = signed_for_target(base, u16::MAX as u64, *v) else {
                    continue;
                };
                let d = d as u16;
                if small[..small_len].contains(&d) {
                    continue;
                }
                if small_len < small.len() {
                    small[small_len] = d;
                    small_len += 1;
                } else {
                    big = true;
                    break;
                }
            }
            if small_len == 0 {
                return [0; 4];
            }
            if big {
                return eval_plain_in_scalar(Some(view), vals, cand);
            }
            column_simd::in_u16(tier, deltas, active, &small[..small_len])
        }
        IntBlockValues::ForU32 { base, deltas } => {
            if !int_for_no_wrap(base, u32::MAX as u64) {
                return eval_plain_in_scalar(Some(view), vals, cand);
            }
            let mut small = [0u32; 8];
            let mut small_len = 0usize;
            let mut big = false;
            for rhs in vals {
                let ColRhs::Int(v) = rhs else { continue };
                let ForTarget::Delta(d) = signed_for_target(base, u32::MAX as u64, *v) else {
                    continue;
                };
                let d = d as u32;
                if small[..small_len].contains(&d) {
                    continue;
                }
                if small_len < small.len() {
                    small[small_len] = d;
                    small_len += 1;
                } else {
                    big = true;
                    break;
                }
            }
            if small_len == 0 {
                return [0; 4];
            }
            if big {
                return eval_plain_in_scalar(Some(view), vals, cand);
            }
            column_simd::in_u32(tier, deltas, active, &small[..small_len])
        }
        IntBlockValues::Full(bytes) => {
            let mut targets = [0i64; 4];
            let mut n = 0usize;
            let mut big = false;
            for rhs in vals {
                let ColRhs::Int(v) = rhs else { continue };
                if targets[..n].contains(v) {
                    continue;
                }
                if n < targets.len() {
                    targets[n] = *v;
                    n += 1;
                } else {
                    big = true;
                    break;
                }
            }
            if n == 0 {
                return [0; 4];
            }
            if big {
                return eval_plain_in_scalar(Some(view), vals, cand);
            }
            column_simd::in_i64(tier, bytes, active, &targets[..n])
        }
    }
}

fn eval_uint_eq(
    view: &ColumnBlockView<'_>,
    value: u64,
    cand: [u64; 4],
    tier: ColumnSimdTier,
) -> [u64; 4] {
    let Some(values) = view.uint_values() else {
        return [0; 4];
    };
    let active = active_mask(view, cand);
    if active == [0; 4] {
        return [0; 4];
    }
    match values {
        UintBlockValues::Empty => [0; 4],
        UintBlockValues::Const(base) => {
            if base == value {
                active
            } else {
                [0; 4]
            }
        }
        UintBlockValues::ForU8 { base, deltas } => {
            if !uint_for_no_wrap(base, u8::MAX as u64) {
                return eval_slot_mask(cand, |slot| view.get_u64(slot) == Some(value));
            }
            match unsigned_for_target(base, u8::MAX as u64, value) {
                ForTarget::Delta(d) => column_simd::eq_u8(tier, deltas, active, d as u8),
                _ => [0; 4],
            }
        }
        UintBlockValues::ForU16 { base, deltas } => {
            if !uint_for_no_wrap(base, u16::MAX as u64) {
                return eval_slot_mask(cand, |slot| view.get_u64(slot) == Some(value));
            }
            match unsigned_for_target(base, u16::MAX as u64, value) {
                ForTarget::Delta(d) => column_simd::eq_u16(tier, deltas, active, d as u16),
                _ => [0; 4],
            }
        }
        UintBlockValues::ForU32 { base, deltas } => {
            if !uint_for_no_wrap(base, u32::MAX as u64) {
                return eval_slot_mask(cand, |slot| view.get_u64(slot) == Some(value));
            }
            match unsigned_for_target(base, u32::MAX as u64, value) {
                ForTarget::Delta(d) => column_simd::eq_u32(tier, deltas, active, d as u32),
                _ => [0; 4],
            }
        }
        UintBlockValues::Full(bytes) => column_simd::eq_u64(tier, bytes, active, value),
    }
}

fn eval_uint_cmp(
    view: &ColumnBlockView<'_>,
    value: u64,
    op: CmpOp,
    cand: [u64; 4],
    tier: ColumnSimdTier,
) -> [u64; 4] {
    let Some(values) = view.uint_values() else {
        return [0; 4];
    };
    let active = active_mask(view, cand);
    if active == [0; 4] {
        return [0; 4];
    }
    match values {
        UintBlockValues::Empty => [0; 4],
        UintBlockValues::Const(base) => {
            if cmp_matches(base.cmp(&value), op) {
                active
            } else {
                [0; 4]
            }
        }
        UintBlockValues::ForU8 { base, deltas } => {
            if !uint_for_no_wrap(base, u8::MAX as u64) {
                return eval_slot_mask(cand, |slot| {
                    view.get_u64(slot)
                        .is_some_and(|v| cmp_matches(v.cmp(&value), op))
                });
            }
            match unsigned_for_target(base, u8::MAX as u64, value) {
                ForTarget::Delta(d) => {
                    column_simd::cmp_u8(tier, deltas, active, op, d as u8)
                }
                target => {
                    let known = for_cmp_short(target, op).unwrap_or(false);
                    if known { active } else { [0; 4] }
                }
            }
        }
        UintBlockValues::ForU16 { base, deltas } => {
            if !uint_for_no_wrap(base, u16::MAX as u64) {
                return eval_slot_mask(cand, |slot| {
                    view.get_u64(slot)
                        .is_some_and(|v| cmp_matches(v.cmp(&value), op))
                });
            }
            match unsigned_for_target(base, u16::MAX as u64, value) {
                ForTarget::Delta(d) => {
                    column_simd::cmp_u16(tier, deltas, active, op, d as u16)
                }
                target => {
                    let known = for_cmp_short(target, op).unwrap_or(false);
                    if known { active } else { [0; 4] }
                }
            }
        }
        UintBlockValues::ForU32 { base, deltas } => {
            if !uint_for_no_wrap(base, u32::MAX as u64) {
                return eval_slot_mask(cand, |slot| {
                    view.get_u64(slot)
                        .is_some_and(|v| cmp_matches(v.cmp(&value), op))
                });
            }
            match unsigned_for_target(base, u32::MAX as u64, value) {
                ForTarget::Delta(d) => {
                    column_simd::cmp_u32(tier, deltas, active, op, d as u32)
                }
                target => {
                    let known = for_cmp_short(target, op).unwrap_or(false);
                    if known { active } else { [0; 4] }
                }
            }
        }
        UintBlockValues::Full(bytes) => column_simd::cmp_u64(tier, bytes, active, op, value),
    }
}

fn eval_uint_in(
    view: &ColumnBlockView<'_>,
    vals: &[ColRhs],
    cand: [u64; 4],
    tier: ColumnSimdTier,
) -> [u64; 4] {
    let Some(values) = view.uint_values() else {
        return [0; 4];
    };
    let active = active_mask(view, cand);
    if active == [0; 4] {
        return [0; 4];
    }
    match values {
        UintBlockValues::Empty => [0; 4],
        UintBlockValues::Const(base) => {
            if vals
                .iter()
                .any(|rhs| matches!(rhs, ColRhs::Uint(v) if *v == base))
            {
                active
            } else {
                [0; 4]
            }
        }
        UintBlockValues::ForU8 { base, deltas } => {
            if !uint_for_no_wrap(base, u8::MAX as u64) {
                return eval_plain_in_scalar(Some(view), vals, cand);
            }
            let mut small = [0u8; 8];
            let mut small_len = 0usize;
            let mut big = false;
            let mut lut = [0u64; 4];
            let mut any = false;
            for rhs in vals {
                let ColRhs::Uint(v) = rhs else { continue };
                let ForTarget::Delta(d) = unsigned_for_target(base, u8::MAX as u64, *v) else {
                    continue;
                };
                let d = d as u8;
                let word = (d >> 6) as usize;
                let bit = 1u64 << (d & 63);
                if lut[word] & bit != 0 {
                    continue;
                }
                lut[word] |= bit;
                any = true;
                if !big {
                    if small_len < small.len() {
                        small[small_len] = d;
                        small_len += 1;
                    } else {
                        big = true;
                    }
                }
            }
            if !any {
                return [0; 4];
            }
            if !big {
                return column_simd::in_u8(tier, deltas, active, &small[..small_len]);
            }
            let mut out = [0u64; 4];
            for_each_set_bit_256(&active, |slot| {
                let d = deltas[slot as usize] as usize;
                if (lut[d >> 6] >> (d & 63)) & 1 != 0 {
                    let s = slot as usize;
                    out[s >> 6] |= 1u64 << (s & 63);
                }
            });
            out
        }
        UintBlockValues::ForU16 { base, deltas } => {
            if !uint_for_no_wrap(base, u16::MAX as u64) {
                return eval_plain_in_scalar(Some(view), vals, cand);
            }
            let mut small = [0u16; 8];
            let mut small_len = 0usize;
            let mut big = false;
            for rhs in vals {
                let ColRhs::Uint(v) = rhs else { continue };
                let ForTarget::Delta(d) = unsigned_for_target(base, u16::MAX as u64, *v) else {
                    continue;
                };
                let d = d as u16;
                if small[..small_len].contains(&d) {
                    continue;
                }
                if small_len < small.len() {
                    small[small_len] = d;
                    small_len += 1;
                } else {
                    big = true;
                    break;
                }
            }
            if small_len == 0 {
                return [0; 4];
            }
            if big {
                return eval_plain_in_scalar(Some(view), vals, cand);
            }
            column_simd::in_u16(tier, deltas, active, &small[..small_len])
        }
        UintBlockValues::ForU32 { base, deltas } => {
            if !uint_for_no_wrap(base, u32::MAX as u64) {
                return eval_plain_in_scalar(Some(view), vals, cand);
            }
            let mut small = [0u32; 8];
            let mut small_len = 0usize;
            let mut big = false;
            for rhs in vals {
                let ColRhs::Uint(v) = rhs else { continue };
                let ForTarget::Delta(d) = unsigned_for_target(base, u32::MAX as u64, *v) else {
                    continue;
                };
                let d = d as u32;
                if small[..small_len].contains(&d) {
                    continue;
                }
                if small_len < small.len() {
                    small[small_len] = d;
                    small_len += 1;
                } else {
                    big = true;
                    break;
                }
            }
            if small_len == 0 {
                return [0; 4];
            }
            if big {
                return eval_plain_in_scalar(Some(view), vals, cand);
            }
            column_simd::in_u32(tier, deltas, active, &small[..small_len])
        }
        UintBlockValues::Full(bytes) => {
            let mut targets = [0u64; 4];
            let mut n = 0usize;
            let mut big = false;
            for rhs in vals {
                let ColRhs::Uint(v) = rhs else { continue };
                if targets[..n].contains(v) {
                    continue;
                }
                if n < targets.len() {
                    targets[n] = *v;
                    n += 1;
                } else {
                    big = true;
                    break;
                }
            }
            if n == 0 {
                return [0; 4];
            }
            if big {
                return eval_plain_in_scalar(Some(view), vals, cand);
            }
            column_simd::in_u64(tier, bytes, active, &targets[..n])
        }
    }
}

fn eval_float_eq(
    view: &ColumnBlockView<'_>,
    value: f64,
    cand: [u64; 4],
    tier: ColumnSimdTier,
) -> [u64; 4] {
    if value.is_nan() {
        return [0; 4];
    }
    let Some(bytes) = view.float_bytes() else {
        return [0; 4];
    };
    let active = active_mask(view, cand);
    column_simd::eq_f64(tier, bytes, active, value)
}

fn eval_float_cmp(
    view: &ColumnBlockView<'_>,
    value: f64,
    op: CmpOp,
    cand: [u64; 4],
    tier: ColumnSimdTier,
) -> [u64; 4] {
    if value.is_nan() {
        return [0; 4];
    }
    let Some(bytes) = view.float_bytes() else {
        return [0; 4];
    };
    let active = active_mask(view, cand);
    column_simd::cmp_f64(tier, bytes, active, op, value)
}

fn eval_float_in(
    view: &ColumnBlockView<'_>,
    vals: &[ColRhs],
    cand: [u64; 4],
    tier: ColumnSimdTier,
) -> [u64; 4] {
    let Some(bytes) = view.float_bytes() else {
        return [0; 4];
    };
    let mut targets = [0.0f64; 4];
    let mut n = 0usize;
    let mut big = false;
    for rhs in vals {
        let ColRhs::Float(v) = rhs else { continue };
        if v.is_nan() {
            continue;
        }
        if targets[..n].contains(v) {
            continue;
        }
        if n < targets.len() {
            targets[n] = *v;
            n += 1;
        } else {
            big = true;
            break;
        }
    }
    if n == 0 {
        return [0; 4];
    }
    if big {
        return eval_plain_in_scalar(Some(view), vals, cand);
    }
    let active = active_mask(view, cand);
    column_simd::in_f64(tier, bytes, active, &targets[..n])
}

fn eval_plain_eq(
    view: Option<&ColumnBlockView<'_>>,
    rhs: &ColRhs,
    cand: [u64; 4],
    tier: ColumnSimdTier,
) -> [u64; 4] {
    let Some(view) = view else {
        return [0; 4];
    };
    match rhs {
        ColRhs::Bool(r) => {
            let Some(values) = view.bool_values_mask() else {
                return [0; 4];
            };
            let active = active_mask(view, cand);
            let mut out = [0u64; 4];
            for w in 0..4 {
                let m = if *r { values[w] } else { !values[w] };
                out[w] = active[w] & m;
            }
            out
        }
        ColRhs::Int(r) => eval_int_eq(view, *r, cand, tier),
        ColRhs::Uint(r) => eval_uint_eq(view, *r, cand, tier),
        ColRhs::Float(r) => eval_float_eq(view, *r, cand, tier),
        ColRhs::Str(_) => eval_slot_mask(cand, |slot| rhs_eq_view(view, slot, rhs)),
    }
}

fn eval_plain_in(
    view: Option<&ColumnBlockView<'_>>,
    vals: &[ColRhs],
    cand: [u64; 4],
    tier: ColumnSimdTier,
) -> [u64; 4] {
    let Some(view) = view else {
        return [0; 4];
    };
    let Some(first) = vals.first() else {
        return [0; 4];
    };
    match first {
        ColRhs::Bool(_) => {
            let Some(values) = view.bool_values_mask() else {
                return [0; 4];
            };
            let mut has_true = false;
            let mut has_false = false;
            for rhs in vals {
                match rhs {
                    ColRhs::Bool(true) => has_true = true,
                    ColRhs::Bool(false) => has_false = true,
                    _ => {}
                }
            }
            let active = active_mask(view, cand);
            let mut out = [0u64; 4];
            for w in 0..4 {
                let mut m = 0u64;
                if has_true {
                    m |= values[w];
                }
                if has_false {
                    m |= !values[w];
                }
                out[w] = active[w] & m;
            }
            out
        }
        ColRhs::Int(_) => eval_int_in(view, vals, cand, tier),
        ColRhs::Uint(_) => eval_uint_in(view, vals, cand, tier),
        ColRhs::Float(_) => eval_float_in(view, vals, cand, tier),
        ColRhs::Str(_) => eval_plain_in_scalar(Some(view), vals, cand),
    }
}

fn eval_plain_cmp(
    view: Option<&ColumnBlockView<'_>>,
    rhs: &ColRhs,
    op: CmpOp,
    cand: [u64; 4],
    tier: ColumnSimdTier,
) -> [u64; 4] {
    let Some(view) = view else {
        return [0; 4];
    };
    match rhs {
        ColRhs::Int(r) => eval_int_cmp(view, *r, op, cand, tier),
        ColRhs::Uint(r) => eval_uint_cmp(view, *r, op, cand, tier),
        ColRhs::Float(r) => eval_float_cmp(view, *r, op, cand, tier),
        ColRhs::Bool(_) => [0; 4],
        ColRhs::Str(r) => {
            if view.is_fsst() {
                [0; 4]
            } else {
                eval_slot_mask(cand, |slot| {
                    view.get_str(slot)
                        .is_some_and(|value| cmp_matches(value.cmp(r.as_slice()), op))
                })
            }
        }
    }
}

fn eval_dict_eq_mask(
    codes: DictBlockCodes<'_>,
    view: &ColumnBlockView<'_>,
    cand: [u64; 4],
    code: u32,
    tier: ColumnSimdTier,
) -> [u64; 4] {
    let active = active_mask(view, cand);
    if active == [0; 4] {
        return [0; 4];
    }
    match codes {
        DictBlockCodes::Empty => [0; 4],
        DictBlockCodes::Const(c) => {
            if c == code {
                active
            } else {
                [0; 4]
            }
        }
        DictBlockCodes::U8(bytes) => match u8::try_from(code) {
            Ok(c) => column_simd::eq_u8(tier, bytes, active, c),
            Err(_) => [0; 4],
        },
        DictBlockCodes::U16(bytes) => match u16::try_from(code) {
            Ok(c) => column_simd::eq_u16(tier, bytes, active, c),
            Err(_) => [0; 4],
        },
        DictBlockCodes::U32(bytes) => column_simd::eq_u32(tier, bytes, active, code),
    }
}

fn eval_dict_range_mask(
    codes: DictBlockCodes<'_>,
    view: &ColumnBlockView<'_>,
    cand: [u64; 4],
    range: &Range<u32>,
    tier: ColumnSimdTier,
) -> [u64; 4] {
    let active = active_mask(view, cand);
    if active == [0; 4] || range.is_empty() {
        return [0; 4];
    }
    match codes {
        DictBlockCodes::Empty => [0; 4],
        DictBlockCodes::Const(c) => {
            if range.contains(&c) {
                active
            } else {
                [0; 4]
            }
        }
        DictBlockCodes::U8(bytes) => {
            if range.start > u8::MAX as u32 {
                return [0; 4];
            }
            let end = range.end.min(u8::MAX as u32 + 1);
            let hi = (end - 1) as u8;
            column_simd::range_u8(tier, bytes, active, range.start as u8, hi)
        }
        DictBlockCodes::U16(bytes) => {
            if range.start > u16::MAX as u32 {
                return [0; 4];
            }
            let end = range.end.min(u16::MAX as u32 + 1);
            let hi = (end - 1) as u16;
            column_simd::range_u16(tier, bytes, active, range.start as u16, hi)
        }
        DictBlockCodes::U32(bytes) => {
            let hi = range.end - 1;
            column_simd::range_u32(tier, bytes, active, range.start, hi)
        }
    }
}

fn eval_dict_in_mask(
    codes: DictBlockCodes<'_>,
    view: &ColumnBlockView<'_>,
    cand: [u64; 4],
    code_list: &[u32],
    tier: ColumnSimdTier,
) -> [u64; 4] {
    let active = active_mask(view, cand);
    if active == [0; 4] || code_list.is_empty() {
        return [0; 4];
    }
    match codes {
        DictBlockCodes::Empty => [0; 4],
        DictBlockCodes::Const(c) => {
            if code_list.contains(&c) {
                active
            } else {
                [0; 4]
            }
        }
        DictBlockCodes::U8(bytes) => {
            let mut buf = [0u8; 8];
            let mut n = 0usize;
            for &code in code_list {
                if let Ok(c) = u8::try_from(code)
                    && !buf[..n].contains(&c)
                {
                    if n == buf.len() {
                        return eval_dict_codes_mask(codes, view, cand, |c| {
                            code_list.contains(&c)
                        });
                    }
                    buf[n] = c;
                    n += 1;
                }
            }
            if n == 0 {
                return [0; 4];
            }
            column_simd::in_u8(tier, bytes, active, &buf[..n])
        }
        DictBlockCodes::U16(bytes) => {
            let mut buf = [0u16; 8];
            let mut n = 0usize;
            for &code in code_list {
                if let Ok(c) = u16::try_from(code)
                    && !buf[..n].contains(&c)
                {
                    if n == buf.len() {
                        return eval_dict_codes_mask(codes, view, cand, |c| {
                            code_list.contains(&c)
                        });
                    }
                    buf[n] = c;
                    n += 1;
                }
            }
            if n == 0 {
                return [0; 4];
            }
            column_simd::in_u16(tier, bytes, active, &buf[..n])
        }
        DictBlockCodes::U32(bytes) => column_simd::in_u32(tier, bytes, active, code_list),
    }
}

impl ResolvedPredicate<'_, '_> {
    fn eval_eq_str_mask(
        &self,
        view: &ColumnBlockView<'_>,
        r: &StrResolved<'_, '_>,
        cand: [u64; 4],
        tier: ColumnSimdTier,
    ) -> [u64; 4] {
        if view.is_fsst() {
            // Compressed-byte equality: compare the stored slice against the literal
            // compressed once per chunk — zero decompression.
            if r.fsst.is_none() {
                return [0; 4];
            }
            let Some(comp) = &r.compressed else {
                return [0; 4];
            };
            let present = view.present_mask();
            let active = [
                present[0] & cand[0],
                present[1] & cand[1],
                present[2] & cand[2],
                present[3] & cand[3],
            ];
            if active == [0; 4] {
                return [0; 4];
            }
            let view = *view;
            return eval_slot_mask(active, |slot| {
                view.fsst_bytes_at(slot) == Some(comp.as_slice())
            });
        }
        if view.is_dict() {
            if r.dict.is_none() {
                return [0; 4];
            }
            let Some(code) = r.code else {
                return [0; 4];
            };
            let Some(codes) = view.dict_codes() else {
                return [0; 4];
            };
            eval_dict_eq_mask(codes, view, cand, code, tier)
        } else {
            let view = *view;
            eval_slot_mask(cand, |slot| view.get_str(slot) == Some(r.raw))
        }
    }

    /// Evaluate this predicate over one 256-slot block, returning a mask restricted to `cand`.
    fn eval_block_mask(
        &self,
        views: &[Option<ColumnBlockView<'_>>],
        cand: [u64; 4],
        tier: ColumnSimdTier,
    ) -> Result<[u64; 4]> {
        if cand == [0; 4] {
            return Ok(cand);
        }
        match self {
            Self::True => Ok(cand),
            Self::False => Ok([0; 4]),
            Self::And(children) => {
                let mut out = cand;
                for child in children {
                    out = child.eval_block_mask(views, out, tier)?;
                    if out == [0; 4] {
                        break;
                    }
                }
                Ok(out)
            }
            Self::Or(children) => {
                let mut remaining = cand;
                let mut out = [0u64; 4];
                for child in children {
                    let m = child.eval_block_mask(views, remaining, tier)?;
                    for i in 0..4 {
                        out[i] |= m[i];
                        remaining[i] &= !m[i];
                    }
                    if remaining == [0; 4] {
                        break;
                    }
                }
                Ok(out)
            }
            Self::Not(child) => Ok(mask_not(
                child.eval_block_mask(views, cand, tier)?,
                cand,
            )),
            Self::IsNull(idx) => match view_at(views, *idx) {
                None => Ok(cand),
                Some(view) => {
                    let p = view.present_mask();
                    Ok([
                        !p[0] & cand[0],
                        !p[1] & cand[1],
                        !p[2] & cand[2],
                        !p[3] & cand[3],
                    ])
                }
            },
            Self::IsNotNull(idx) => match view_at(views, *idx) {
                None => Ok([0; 4]),
                Some(view) => {
                    let p = view.present_mask();
                    Ok([p[0] & cand[0], p[1] & cand[1], p[2] & cand[2], p[3] & cand[3]])
                }
            },
            Self::EqPlain(idx, rhs) => Ok(eval_plain_eq(view_at(views, *idx), rhs, cand, tier)),
            Self::NotEqPlain(idx, rhs) => {
                let eq = eval_plain_eq(view_at(views, *idx), rhs, cand, tier);
                Ok(mask_not(eq, cand))
            }
            Self::InPlain(idx, vals) => {
                Ok(eval_plain_in(view_at(views, *idx), vals, cand, tier))
            }
            Self::CmpPlain(idx, op, rhs) => {
                Ok(eval_plain_cmp(view_at(views, *idx), rhs, *op, cand, tier))
            }
            Self::EqStr(idx, r) => {
                let Some(view) = view_at(views, *idx) else {
                    return Ok([0; 4]);
                };
                Ok(self.eval_eq_str_mask(view, r, cand, tier))
            }
            Self::NotEqStr(idx, r) => {
                let Some(view) = view_at(views, *idx) else {
                    return Ok(cand);
                };
                let eq = self.eval_eq_str_mask(view, r, cand, tier);
                Ok(mask_not(eq, cand))
            }
            Self::InStr(idx, r) => {
                let Some(view) = view_at(views, *idx) else {
                    return Ok([0; 4]);
                };
                if view.is_fsst() {
                    if r.fsst.is_none() || r.compressed.is_empty() {
                        return Ok([0; 4]);
                    }
                    let present = view.present_mask();
                    let active = [
                        present[0] & cand[0],
                        present[1] & cand[1],
                        present[2] & cand[2],
                        present[3] & cand[3],
                    ];
                    if active == [0; 4] {
                        return Ok([0; 4]);
                    }
                    let view = *view;
                    Ok(eval_slot_mask(active, |slot| {
                        view.fsst_bytes_at(slot)
                            .is_some_and(|b| r.compressed.iter().any(|c| c.as_slice() == b))
                    }))
                } else if view.is_dict() {
                    if r.dict.is_none() || r.codes.is_empty() {
                        return Ok([0; 4]);
                    }
                    let Some(codes) = view.dict_codes() else {
                        return Ok([0; 4]);
                    };
                    if let Some(bits) = &r.bitset {
                        Ok(eval_dict_codes_mask(codes, view, cand, |code| {
                            bit_test(bits, code, r.dict_len)
                        }))
                    } else {
                        Ok(eval_dict_in_mask(codes, view, cand, &r.codes, tier))
                    }
                } else {
                    let view = *view;
                    Ok(eval_slot_mask(cand, |slot| {
                        view.get_str(slot)
                            .is_some_and(|value| r.raw.contains(&value))
                    }))
                }
            }
            Self::CmpStr(idx, r) => {
                let Some(view) = view_at(views, *idx) else {
                    return Ok([0; 4]);
                };
                if view.is_dict() {
                    if r.dict.is_none() {
                        return Ok([0; 4]);
                    }
                    if let Some(range) = &r.range {
                        if range.is_empty() {
                            return Ok([0; 4]);
                        }
                        if range.start == 0 && range.end as usize == r.dict_len {
                            return Ok(active_mask(view, cand));
                        }
                        let Some(codes) = view.dict_codes() else {
                            return Ok([0; 4]);
                        };
                        return Ok(eval_dict_range_mask(codes, view, cand, range, tier));
                    }
                    let Some(mask) = &r.code_mask else {
                        return Ok([0; 4]);
                    };
                    let Some(codes) = view.dict_codes() else {
                        return Ok([0; 4]);
                    };
                    Ok(eval_dict_codes_mask(codes, view, cand, |code| {
                        bit_test(mask, code, r.dict_len)
                    }))
                } else if view.is_fsst() {
                    // FSST is not order-preserving, but the compressed form can be
                    // compared against the literal in registers: walk each active
                    // candidate's symbols and stop at the first differing byte.
                    let Some(table) = r.fsst else {
                        return Ok([0; 4]);
                    };
                    let present = view.present_mask();
                    let active = [
                        present[0] & cand[0],
                        present[1] & cand[1],
                        present[2] & cand[2],
                        present[3] & cand[3],
                    ];
                    if active == [0; 4] {
                        return Ok([0; 4]);
                    }
                    let view = *view;
                    let op = r.op;
                    let raw = r.raw;
                    let mut out = [0u64; 4];
                    let mut err: Option<TreeError> = None;
                    for_each_set_bit_256(&active, |slot| {
                        if err.is_some() {
                            return;
                        }
                        let Some(comp) = view.fsst_bytes_at(slot) else {
                            return;
                        };
                        match table.cmp_compressed_to_bytes(comp, raw) {
                            Ok(ord) => {
                                if cmp_matches(ord, op) {
                                    let ss = slot as usize;
                                    out[ss >> 6] |= 1u64 << (ss & 63);
                                }
                            }
                            Err(e) => err = Some(e),
                        }
                    });
                    match err {
                        Some(e) => Err(e),
                        None => Ok(out),
                    }
                } else {
                    let view = *view;
                    let op = r.op;
                    let raw = r.raw;
                    Ok(eval_slot_mask(cand, |slot| {
                        view.get_str(slot)
                            .is_some_and(|value| cmp_matches(value.cmp(raw), op))
                    }))
                }
            }
        }
    }
}

#[inline]
fn dict_ref(
    dicts: &[Option<Arc<ColumnDict>>],
    idx: usize,
) -> Option<&ColumnDict> {
    dicts.get(idx).and_then(|d| d.as_deref())
}

#[inline]
fn fsst_ref(
    fssts: &[Option<Arc<ColumnFsstTable>>],
    idx: usize,
) -> Option<&ColumnFsstTable> {
    fssts.get(idx).and_then(|t| t.as_deref())
}

#[inline]
fn cmp_matches(ord: std::cmp::Ordering, op: CmpOp) -> bool {
    match op {
        CmpOp::Lt => ord == std::cmp::Ordering::Less,
        CmpOp::Lte => ord != std::cmp::Ordering::Greater,
        CmpOp::Gt => ord == std::cmp::Ordering::Greater,
        CmpOp::Gte => ord != std::cmp::Ordering::Less,
    }
}

fn ensure_dicts_present(
    views: &[Option<ColumnBlockView<'_>>],
    dicts: &[Option<Arc<ColumnDict>>],
) -> Result<()> {
    for (idx, view) in views.iter().enumerate() {
        if let Some(view) = view
            && view.is_dict()
            && dicts.get(idx).is_none_or(|d| d.is_none())
        {
            return Err(TreeError::CorruptedData(
                "dictionary-encoded ColumnBlock is missing its chunk dictionary".into(),
            ));
        }
    }
    Ok(())
}

fn ensure_fssts_present(
    views: &[Option<ColumnBlockView<'_>>],
    fssts: &[Option<Arc<ColumnFsstTable>>],
) -> Result<()> {
    for (idx, view) in views.iter().enumerate() {
        if let Some(view) = view
            && view.is_fsst()
            && fssts.get(idx).is_none_or(|t| t.is_none())
        {
            return Err(TreeError::CorruptedData(
                "FSST-encoded ColumnBlock is missing its chunk FSST table".into(),
            ));
        }
    }
    Ok(())
}

#[inline]
fn view_at<'v, 'a>(
    views: &'v [Option<ColumnBlockView<'a>>],
    idx: usize,
) -> Option<&'v ColumnBlockView<'a>> {
    views.get(idx).and_then(|v| v.as_ref())
}

/// Resolve `attr` to its dense slot and declared type.
fn slot_for(
    schema: &CollectionSchema,
    attrs: &[AttrId],
    attr: &str,
) -> Option<(usize, AttributeType)> {
    let entry = schema.get_by_name(attr)?;
    let idx = attrs.iter().position(|&id| id == entry.id)?;
    Some((idx, entry.attr_type))
}

/// Normalize a non-null [`ScalarValue`] to `ty`, returning `None` on a type mismatch.
fn normalize_rhs(value: &ScalarValue, ty: AttributeType) -> Option<ColRhs> {
    match (ty, value) {
        (AttributeType::Bool, ScalarValue::Bool(v)) => Some(ColRhs::Bool(*v)),
        (AttributeType::Int, ScalarValue::Int(v)) => Some(ColRhs::Int(*v)),
        (AttributeType::Uint, ScalarValue::Uint(v)) => Some(ColRhs::Uint(*v)),
        (AttributeType::Float, ScalarValue::Float(v)) => Some(ColRhs::Float(*v)),
        (AttributeType::String, ScalarValue::String(v)) => Some(ColRhs::Str(v.as_bytes().to_vec())),
        _ => None,
    }
}

fn compile_predicate(
    schema: &CollectionSchema,
    attrs: &[AttrId],
    filter: &Filter,
) -> ColumnPredicate {
    match filter {
        Filter::And(children) => ColumnPredicate::And(
            children
                .iter()
                .map(|c| compile_predicate(schema, attrs, c))
                .collect(),
        ),
        Filter::Or(children) => ColumnPredicate::Or(
            children
                .iter()
                .map(|c| compile_predicate(schema, attrs, c))
                .collect(),
        ),
        Filter::Not(child) => {
            ColumnPredicate::Not(Box::new(compile_predicate(schema, attrs, child)))
        }
        Filter::IsNull(attr) => slot_for(schema, attrs, attr)
            .map_or(ColumnPredicate::False, |(idx, _)| {
                ColumnPredicate::IsNull(idx)
            }),
        Filter::IsNotNull(attr) => slot_for(schema, attrs, attr)
            .map_or(ColumnPredicate::False, |(idx, _)| {
                ColumnPredicate::IsNotNull(idx)
            }),
        Filter::Eq(attr, rhs) | Filter::NotEq(attr, rhs) => {
            let is_not = matches!(filter, Filter::NotEq(_, _));
            let Some((idx, ty)) = slot_for(schema, attrs, attr) else {
                return ColumnPredicate::False;
            };
            if matches!(rhs, ScalarValue::Null) {
                return if is_not {
                    ColumnPredicate::IsNotNull(idx)
                } else {
                    ColumnPredicate::IsNull(idx)
                };
            }
            match normalize_rhs(rhs, ty) {
                Some(rhs) if is_not => ColumnPredicate::NotEq(idx, rhs),
                Some(rhs) => ColumnPredicate::Eq(idx, rhs),
                // A type-mismatched operand can never compare equal; `NotEq` is then always true.
                None if is_not => ColumnPredicate::True,
                None => ColumnPredicate::False,
            }
        }
        Filter::In(attr, values) | Filter::NotIn(attr, values) => {
            let is_not = matches!(filter, Filter::NotIn(_, _));
            let Some((idx, ty)) = slot_for(schema, attrs, attr) else {
                return ColumnPredicate::False;
            };
            let has_null = values.iter().any(|v| matches!(v, ScalarValue::Null));
            let mut normalized: Vec<ColRhs> = Vec::new();
            for value in values.iter().filter(|v| !matches!(v, ScalarValue::Null)) {
                if let Some(rhs) = normalize_rhs(value, ty)
                    && !normalized.contains(&rhs)
                {
                    normalized.push(rhs);
                }
            }
            let pred = if has_null {
                ColumnPredicate::Or(vec![
                    ColumnPredicate::IsNull(idx),
                    ColumnPredicate::In(idx, normalized),
                ])
            } else {
                ColumnPredicate::In(idx, normalized)
            };
            if is_not {
                ColumnPredicate::Not(Box::new(pred))
            } else {
                pred
            }
        }
        Filter::Lt(attr, rhs)
        | Filter::Lte(attr, rhs)
        | Filter::Gt(attr, rhs)
        | Filter::Gte(attr, rhs) => {
            let op = match filter {
                Filter::Lt(..) => CmpOp::Lt,
                Filter::Lte(..) => CmpOp::Lte,
                Filter::Gt(..) => CmpOp::Gt,
                _ => CmpOp::Gte,
            };
            let Some((idx, ty)) = slot_for(schema, attrs, attr) else {
                return ColumnPredicate::False;
            };
            normalize_rhs(rhs, ty).map_or(ColumnPredicate::False, |rhs| {
                ColumnPredicate::Cmp(idx, op, rhs)
            })
        }
        _ => ColumnPredicate::False,
    }
}

pub(crate) fn filter_is_columnar_scalar_only(schema: &CollectionSchema, filter: &Filter) -> bool {
    let is_col_scalar = |attr: &str| {
        schema.get_by_name(attr).is_some_and(|e| {
            e.is_columnar() && !e.attr_type.is_array()
        })
    };
    match filter {
        Filter::And(ch) | Filter::Or(ch) => {
            ch.iter().all(|c| filter_is_columnar_scalar_only(schema, c))
        }
        Filter::Not(c) => filter_is_columnar_scalar_only(schema, c),
        Filter::Eq(a, _)
        | Filter::NotEq(a, _)
        | Filter::In(a, _)
        | Filter::NotIn(a, _)
        | Filter::IsNull(a)
        | Filter::IsNotNull(a)
        | Filter::Gt(a, _)
        | Filter::Gte(a, _)
        | Filter::Lt(a, _)
        | Filter::Lte(a, _) => is_col_scalar(a),
        _ => false,
    }
}

pub(super) fn collect_filter_attr_ids(
    schema: &CollectionSchema,
    filter: &Filter,
    out: &mut Vec<AttrId>,
) {
    let push_attr = |attr: &str, out: &mut Vec<AttrId>| {
        if let Some(e) = schema.get_by_name(attr)
            && !out.contains(&e.id)
        {
            out.push(e.id);
        }
    };
    match filter {
        Filter::And(ch) | Filter::Or(ch) => {
            for c in ch {
                collect_filter_attr_ids(schema, c, out);
            }
        }
        Filter::Not(c) => collect_filter_attr_ids(schema, c, out),
        Filter::Eq(a, _)
        | Filter::NotEq(a, _)
        | Filter::In(a, _)
        | Filter::NotIn(a, _)
        | Filter::IsNull(a)
        | Filter::IsNotNull(a)
        | Filter::Gt(a, _)
        | Filter::Gte(a, _)
        | Filter::Lt(a, _)
        | Filter::Lte(a, _) => push_attr(a, out),
        _ => {}
    }
}

/// Append all set slots of a block mask to `out` as ascending local ids, using bitmap range
/// insertion for contiguous runs.
fn append_block_mask(out: &mut RoaringBitmap, blk: u32, mask: [u64; 4]) {
    let base = blk << 8;
    let mut slot = 0usize;
    while slot < 256 {
        if (mask[slot >> 6] >> (slot & 63)) & 1 == 0 {
            slot += 1;
            continue;
        }
        let start = slot;
        slot += 1;
        while slot < 256 && ((mask[slot >> 6] >> (slot & 63)) & 1) != 0 {
            slot += 1;
        }
        out.insert_range((base | start as u32)..=(base | (slot - 1) as u32));
    }
}

/// Evaluate `compiled` over the candidate locals of one columnized segment.
pub(super) fn eval_column_filter_segment(
    storage: &Storage,
    compiled: &CompiledColumnFilter,
    seg: SegmentId,
    cand_bm: &RoaringBitmap,
) -> Result<RoaringBitmap> {
    let attrs = compiled.attrs();

    let mut by_block: Vec<(u32, [u64; 4])> = Vec::new();
    for local in cand_bm.iter() {
        let blk = local >> 8;
        let slot = (local & 0xFF) as usize;
        if let Some(last) = by_block.last_mut()
            && last.0 == blk
        {
            last.1[slot >> 6] |= 1u64 << (slot & 63);
        } else {
            let mut m = [0u64; 4];
            m[slot >> 6] |= 1u64 << (slot & 63);
            by_block.push((blk, m));
        }
    }

    let mut keys: Vec<(SegmentId, AttrId, u32)> =
        Vec::with_capacity(by_block.len() * attrs.len().max(1));
    for &attr in attrs {
        for &(blk, _) in &by_block {
            keys.push((seg, attr, blk));
        }
    }
    // `keys` is emitted in ascending `(seg, attr, block)` order regardless of attribute count.
    let slices = storage.multi_get_column_blocks_pinned(&keys, true)?;

    let num_blocks = by_block.len();
    let mut out = RoaringBitmap::new();
    let mut views: Vec<Option<ColumnBlockView<'_>>> = vec![None; attrs.len()];
    let mut dicts: Vec<Option<Arc<ColumnDict>>> = vec![None; attrs.len()];
    let mut fssts: Vec<Option<Arc<ColumnFsstTable>>> = vec![None; attrs.len()];
    let mut block_idx = 0usize;
    while block_idx < by_block.len() {
        let chunk = by_block[block_idx].0 >> 8;
        let mut chunk_end = block_idx + 1;
        while chunk_end < by_block.len() && (by_block[chunk_end].0 >> 8) == chunk {
            chunk_end += 1;
        }
        for (ai, &attr) in attrs.iter().enumerate() {
            if compiled.dict_attrs[ai] {
                dicts[ai] = storage.get_column_dict(seg, attr, chunk)?;
            } else {
                dicts[ai] = None;
            }
            if compiled.fsst_attrs[ai] {
                fssts[ai] = storage.get_column_fsst(seg, attr, chunk)?;
            } else {
                fssts[ai] = None;
            }
        }
        let resolved = compiled.predicate.resolve(&dicts, &fssts);
        for bi in block_idx..chunk_end {
            for (ai, view) in views.iter_mut().enumerate() {
                let opt_slice = &slices[ai * num_blocks + bi];
                *view = opt_slice
                    .as_ref()
                    .map(|s| ColumnBlockView::parse(s))
                    .transpose()?;
            }
            ensure_dicts_present(&views, &dicts)?;
            ensure_fssts_present(&views, &fssts)?;
            let (blk, mask) = by_block[bi];
            let matched = resolved.eval_block_mask(&views, mask, compiled.simd_tier)?;
            if matched != [0; 4] {
                append_block_mask(&mut out, blk, matched);
            }
        }
        block_idx = chunk_end;
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AttributeConfig, AttributeType, AttributeValue, Attributes, Collection, CollectionConfig,
        Document, ScalarValue,
    };

    #[test]
    fn candidate_filter_batches_blocks_and_leaves_open_rows_for_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let config = CollectionConfig::without_vectors()
            .with_seal_rows(512)
            .with_attribute("score", AttributeType::Float, true)
            .with_attribute("enabled", AttributeType::Bool, true);
        let mut collection = Collection::open(dir.path(), config).unwrap();
        let docs: Vec<_> = (0..=512)
            .map(|id| {
                let mut attributes = Attributes::new();
                // Every score in the second block is null, so that score block has no key.
                if id < 256 {
                    attributes.insert("score".into(), (id as f64).into());
                }
                attributes.insert("enabled".into(), (id % 2 == 0).into());
                Document {
                    id,
                    embedding: None,
                    attributes,
                }
            })
            .collect();
        collection.upsert_batch(&docs).unwrap();

        let filter = Filter::And(vec![
            Filter::Eq("enabled".into(), true.into()),
            Filter::Not(Box::new(Filter::Gte("score".into(), 100.0.into()))),
        ]);
        let column_filter = ColumnFilter::new(&collection.schema, &filter).unwrap();
        let snap = collection.segment_snapshot();
        let columnized = |seg| {
            snap.get(seg).is_some_and(|e| {
                e.meta.state == izzydb_storage::codec::SegmentState::Sealed
                    && e.meta.flags & izzydb_storage::codec::SEG_FLAG_HAS_COLUMNS != 0
            })
        };
        let rows = [
            RowId::new(0, 0),
            RowId::new(0, 100),
            RowId::new(0, 256),
            RowId::new(0, 257),
            RowId::new(1, 0),
        ];
        assert_eq!(
            column_filter
                .match_candidates(&collection.storage, columnized, &rows)
                .unwrap(),
            Some(vec![Some(true), Some(false), Some(true), Some(false), None]),
        );
        let sparse_rows = [rows[0], rows[2]];
        assert_eq!(
            column_filter
                .match_candidates(&collection.storage, columnized, &sparse_rows)
                .unwrap(),
            None,
        );
    }

    #[test]
    fn simd_float_block_handles_nan_and_signed_zero() {
        let values = [
            f64::NAN,
            -0.0,
            0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -1.0,
            1.0,
            2.0,
        ];
        let mut builder = izzydb_storage::column::ColumnBlockBuilder::new(AttributeType::Float);
        for (slot, &value) in values.iter().enumerate() {
            builder
                .set_attr_value(slot as u8, &AttributeValue::Float(value))
                .unwrap();
        }
        let bytes = builder.encode();
        let view = ColumnBlockView::parse(&bytes).unwrap();
        let cand = [0xFFu64, 0, 0, 0];
        let mask_of = |slots: &[u8]| {
            slots.iter().fold([0u64; 4], |mut m, &slot| {
                m[(slot >> 6) as usize] |= 1u64 << (slot & 63);
                m
            })
        };
        let tier = ColumnSimdTier::detect();
        for tier in [ColumnSimdTier::Scalar, tier] {
            assert_eq!(eval_float_eq(&view, 0.0, cand, tier), mask_of(&[1, 2]));
            assert_eq!(eval_float_eq(&view, f64::NAN, cand, tier), [0; 4]);
            assert_eq!(
                mask_not(eval_float_eq(&view, 0.0, cand, tier), cand),
                mask_of(&[0, 3, 4, 5, 6, 7])
            );
            assert_eq!(
                eval_float_cmp(&view, 0.0, CmpOp::Lt, cand, tier),
                mask_of(&[4, 5])
            );
            assert_eq!(
                eval_float_cmp(&view, 0.0, CmpOp::Lte, cand, tier),
                mask_of(&[1, 2, 4, 5])
            );
            assert_eq!(
                eval_float_cmp(&view, 0.0, CmpOp::Gt, cand, tier),
                mask_of(&[3, 6, 7])
            );
            assert_eq!(
                eval_float_cmp(&view, 0.0, CmpOp::Gte, cand, tier),
                mask_of(&[1, 2, 3, 6, 7])
            );
            assert_eq!(
                eval_float_cmp(&view, f64::NAN, CmpOp::Lt, cand, tier),
                [0; 4]
            );
            let in_vals = [ColRhs::Float(f64::NAN), ColRhs::Float(0.0), ColRhs::Float(1.0)];
            assert_eq!(
                eval_float_in(&view, &in_vals, cand, tier),
                mask_of(&[1, 2, 6])
            );
            assert_eq!(
                eval_float_in(&view, &[ColRhs::Float(f64::NAN)], cand, tier),
                [0; 4]
            );
        }
    }

    #[test]
    fn simd_column_filter_matches_oracle_across_types_nulls_and_masks() {
        let dir = tempfile::tempdir().unwrap();
        let config = CollectionConfig::without_vectors()
            .with_seal_rows(1024)
            .with_attribute("b", AttributeType::Bool, true)
            .with_attribute("i8", AttributeType::Int, true)
            .with_attribute("i16", AttributeType::Int, true)
            .with_attribute("i32", AttributeType::Int, true)
            .with_attribute("i64", AttributeType::Int, true)
            .with_attribute("u8", AttributeType::Uint, true)
            .with_attribute("u64", AttributeType::Uint, true)
            .with_attribute("f", AttributeType::Float, true)
            .with_attribute("raw", AttributeType::String, true)
            .with_attribute_config(
                AttributeConfig::new("dict", AttributeType::String)
                    .filterable(true)
                    .with_dictionary(true),
            );
        let mut collection = Collection::open(dir.path(), config).unwrap();
        let cats = ["alpha", "beta", "gamma", "delta", "epsilon"];
        let mut oracle_attrs = Vec::new();
        let mut docs = Vec::with_capacity(512);
        for i in 0..512u64 {
            let mut a = Attributes::new();
            if i % 9 != 0 {
                a.insert("b".into(), (i % 3 == 0).into());
            }
            if i % 11 != 0 {
                a.insert("i8".into(), (-128i64 + (i % 256) as i64).into());
            }
            if i % 13 != 0 {
                let v = match i {
                    1 => -30_000i64,
                    2 => 35_535i64,
                    _ => -30_000 + ((i * 257) % 40_000) as i64,
                };
                a.insert("i16".into(), v.into());
            }
            if i % 17 != 0 {
                let v = match i {
                    1 => -2_000_000_000i64,
                    2 => 2_294_967_295i64,
                    _ => -2_000_000_000 + ((i * 10_000_019) % 4_000_000_000) as i64,
                };
                a.insert("i32".into(), v.into());
            }
            if i % 19 != 0 {
                let v = match i {
                    1 => -5_000_000_000_000i64,
                    2 => 5_000_000_000_000i64,
                    _ => (i as i64 - 256) * 10_000_000_000,
                };
                a.insert("i64".into(), v.into());
            }
            if i % 7 != 0 {
                a.insert("u8".into(), (1000 + i % 160).into());
            }
            if i % 23 != 0 {
                let v = match i {
                    1 => 10_000_000_000_000u64,
                    2 => 10_000_000_000_000u64 + u32::MAX as u64,
                    _ => 10_000_000_000_000u64 + (i % 1000) * 1_000_000,
                };
                a.insert("u64".into(), v.into());
            }
            if i % 29 != 0 {
                let v = match i % 10 {
                    0 => -2.5,
                    1 => -0.0,
                    2 => 0.0,
                    3 => f64::INFINITY,
                    4 => f64::NEG_INFINITY,
                    _ => ((i % 37) as f64 - 18.0) * 0.5,
                };
                a.insert("f".into(), v.into());
            }
            if i % 31 != 0 {
                a.insert("dict".into(), cats[(i as usize) % cats.len()].into());
            }
            if i % 37 != 0 {
                a.insert("raw".into(), format!("r{}", i % 4).into());
            }
            oracle_attrs.push(a.clone());
            docs.push(Document {
                id: i,
                embedding: None,
                attributes: a,
            });
        }
        collection.upsert_batch(&docs).unwrap();
        collection.seal().unwrap();

        let big_set: Vec<i64> = (-60..=-49).collect();
        let mixed_i8: Vec<ScalarValue> = big_set
            .iter()
            .map(|&v| ScalarValue::Int(v))
            .chain(std::iter::once(ScalarValue::Int(500)))
            .collect();
        let mixed_u8: Vec<ScalarValue> = (1000u64..=1011).map(ScalarValue::Uint).collect();
        let filters: Vec<Filter> = vec![
            Filter::Eq("b".into(), true.into()),
            Filter::NotEq("b".into(), true.into()),
            Filter::In("b".into(), vec![true.into(), false.into()]),
            Filter::Eq("i8".into(), 0i64.into()),
            Filter::NotEq("i8".into(), 0i64.into()),
            Filter::Lt("i8".into(), (-128i64).into()),
            Filter::Lte("i8".into(), (-128i64).into()),
            Filter::Gt("i8".into(), 127i64.into()),
            Filter::Gte("i8".into(), 127i64.into()),
            Filter::Lt("i8".into(), (-500i64).into()),
            Filter::Gt("i8".into(), 500i64.into()),
            Filter::In("i8".into(), mixed_i8),
            Filter::Lt("i16".into(), (-30_000i64).into()),
            Filter::Gt("i16".into(), 35_535i64.into()),
            Filter::Gte("i16".into(), (-30_000i64).into()),
            Filter::Eq("i16".into(), 35_535i64.into()),
            Filter::NotEq("i16".into(), 35_535i64.into()),
            Filter::Lt("i16".into(), (-10_000_000i64).into()),
            Filter::Gt("i16".into(), 10_000_000i64.into()),
            Filter::In(
                "i16".into(),
                (-30_000i64..=-29_991).map(ScalarValue::Int).collect(),
            ),
            Filter::Lt("i32".into(), (-2_000_000_000i64).into()),
            Filter::Gt("i32".into(), 2_294_967_295i64.into()),
            Filter::Lte("i32".into(), (-3_000_000_000i64).into()),
            Filter::Gte("i32".into(), 3_000_000_000i64.into()),
            Filter::Eq("i32".into(), 2_294_967_295i64.into()),
            Filter::In(
                "i32".into(),
                vec![
                    ScalarValue::Int(-2_000_000_000),
                    ScalarValue::Int(0),
                    ScalarValue::Int(2_294_967_295),
                    ScalarValue::Int(7),
                ],
            ),
            Filter::Lt("i64".into(), 0i64.into()),
            Filter::Gte("i64".into(), 0i64.into()),
            Filter::Eq("i64".into(), 5_000_000_000_000i64.into()),
            Filter::In(
                "i64".into(),
                vec![
                    ScalarValue::Int(-5_000_000_000_000),
                    ScalarValue::Int(0),
                    ScalarValue::Int(5_000_000_000_000),
                    ScalarValue::Int(1),
                    ScalarValue::Int(9),
                ],
            ),
            Filter::Gte("u8".into(), 1005u64.into()),
            Filter::Eq("u8".into(), 1000u64.into()),
            Filter::Lte("u8".into(), 1159u64.into()),
            Filter::NotEq("u8".into(), 1005u64.into()),
            Filter::Lt("u8".into(), 900u64.into()),
            Filter::In("u8".into(), mixed_u8),
            Filter::Eq("u64".into(), 10_000_000_000_000u64.into()),
            Filter::Gte("u64".into(), (10_000_000_000_000u64 + u32::MAX as u64).into()),
            Filter::Lt("u64".into(), 0u64.into()),
            Filter::In(
                "u64".into(),
                vec![
                    ScalarValue::Uint(10_000_000_000_000),
                    ScalarValue::Uint(10_000_000_001_000_000),
                    ScalarValue::Uint(0),
                    ScalarValue::Uint(1),
                    ScalarValue::Uint(2),
                ],
            ),
            Filter::Lt("f".into(), 0.0.into()),
            Filter::Lte("f".into(), 0.0.into()),
            Filter::Gt("f".into(), 0.0.into()),
            Filter::Gte("f".into(), 0.0.into()),
            Filter::Eq("f".into(), 0.0.into()),
            Filter::NotEq("f".into(), 0.0.into()),
            Filter::Eq("f".into(), f64::NAN.into()),
            Filter::NotEq("f".into(), f64::NAN.into()),
            Filter::Lt("f".into(), f64::NAN.into()),
            Filter::In(
                "f".into(),
                vec![
                    ScalarValue::Float(0.0),
                    ScalarValue::Float(1.0),
                    ScalarValue::Float(f64::NAN),
                ],
            ),
            Filter::In(
                "f".into(),
                vec![
                    ScalarValue::Float(-2.0),
                    ScalarValue::Float(0.0),
                    ScalarValue::Float(1.0),
                    ScalarValue::Float(2.0),
                    ScalarValue::Float(3.0),
                    ScalarValue::Float(f64::INFINITY),
                ],
            ),
            Filter::Eq("dict".into(), "alpha".into()),
            Filter::Eq("dict".into(), "missing".into()),
            Filter::NotEq("dict".into(), "alpha".into()),
            Filter::In(
                "dict".into(),
                vec!["alpha".into(), "gamma".into(), "missing".into()],
            ),
            Filter::Gt("dict".into(), "beta".into()),
            Filter::Lt("dict".into(), "delta".into()),
            Filter::In(
                "dict".into(),
                vec![
                    "alpha".into(),
                    "beta".into(),
                    "gamma".into(),
                    "delta".into(),
                    "epsilon".into(),
                ],
            ),
            Filter::Eq("raw".into(), "r2".into()),
            Filter::NotEq("raw".into(), "r2".into()),
            Filter::In("raw".into(), vec!["r0".into(), "r2".into()]),
            Filter::Gt("raw".into(), "r1".into()),
            Filter::And(vec![
                Filter::Lt("f".into(), 5.0.into()),
                Filter::Eq("b".into(), true.into()),
                Filter::In("dict".into(), vec!["alpha".into(), "gamma".into()]),
            ]),
            Filter::Or(vec![
                Filter::Lt("f".into(), (-5.0).into()),
                Filter::Gt("i8".into(), 100i64.into()),
                Filter::Eq("dict".into(), "delta".into()),
            ]),
            Filter::Not(Box::new(Filter::And(vec![
                Filter::Gte("u8".into(), 1050u64.into()),
                Filter::Lte("u8".into(), 1100u64.into()),
            ]))),
            Filter::And(vec![
                Filter::IsNotNull("b".into()),
                Filter::NotEq("u8".into(), 1001u64.into()),
                Filter::Lt("i16".into(), 0i64.into()),
            ]),
            Filter::Or(vec![
                Filter::IsNull("dict".into()),
                Filter::And(vec![
                    Filter::Eq("dict".into(), "epsilon".into()),
                    Filter::Gt("f".into(), 0.0.into()),
                ]),
            ]),
        ];

        // Dense masks, all-active block masks, sparse per-word masks, and mixed sparse/dense words.
        let all_rows: Vec<RowId> = (0..512).map(|i| RowId::new(0, i)).collect();
        let block0_rows: Vec<RowId> = (0..256).map(|i| RowId::new(0, i)).collect();
        let sparse_rows: Vec<RowId> = (0..2u32)
            .flat_map(|block| {
                (0..4u32).flat_map(move |word| {
                    [0u32, 3 + word, 40 + word]
                        .into_iter()
                        .map(move |slot| RowId::new(0, (block << 8) | (word * 64 + slot)))
                })
            })
            .collect();
        let mixed_rows: Vec<RowId> = {
            let mut rows = Vec::new();
            let counts = [[1usize, 4, 30, 64], [2, 16, 64, 1]];
            for (block, block_counts) in counts.iter().enumerate() {
                for (word, &count) in block_counts.iter().enumerate() {
                    for slot in 0..count {
                        rows.push(RowId::new(
                            0,
                            (block as u32) << 8 | ((word * 64 + slot) as u32),
                        ));
                    }
                }
            }
            rows
        };

        let snap = collection.segment_snapshot();
        let columnized = |seg| {
            snap.get(seg).is_some_and(|e| {
                e.meta.state == izzydb_storage::codec::SegmentState::Sealed
                    && e.meta.flags & izzydb_storage::codec::SEG_FLAG_HAS_COLUMNS != 0
            })
        };
        for filter in &filters {
            let column_filter = ColumnFilter::new(&collection.schema, filter).unwrap();
            for candidates in [&all_rows, &block0_rows, &sparse_rows, &mixed_rows] {
                let got = column_filter
                    .match_candidates(&collection.storage, columnized, candidates)
                    .unwrap()
                    .expect("filter should evaluate per candidate");
                assert_eq!(got.len(), candidates.len());
                for (&row, cell) in candidates.iter().zip(got.iter()) {
                    let expected = filter.matches(&oracle_attrs[row.local() as usize]);
                    assert_eq!(
                        *cell,
                        Some(expected),
                        "filter={filter:?} row={row:?}",
                    );
                }
            }
        }
    }
}
