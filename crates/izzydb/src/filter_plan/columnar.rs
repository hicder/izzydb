//! Columnar block filter evaluation.

use std::ops::Range;
use std::sync::Arc;

use roaring::RoaringBitmap;

use izzydb_core::config::{AttrId, RowId, SegmentId, for_each_set_bit_256};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::filter::Filter;
use izzydb_core::schema::{AttributeType, CollectionSchema, ScalarValue};
use izzydb_storage::column::{
    CmpOp, ColumnBlockView, ColumnDict, ColumnFsstTable, DictBlockCodes,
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
        let keys: Vec<_> = blocks
            .iter()
            .flat_map(|&(seg, block, _)| attrs.iter().map(move |&attr| (seg, attr, block)))
            .collect();
        let slices = storage.multi_get_column_blocks_pinned(&keys, attrs.len() == 1)?;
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
                    let slice = &slices[slice_start + ai];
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
                let matched = resolved.eval_block_mask(&views, mask)?;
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
#[derive(Debug, Clone)]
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

impl ResolvedPredicate<'_, '_> {
    fn eval_eq_str_mask(
        &self,
        view: &ColumnBlockView<'_>,
        r: &StrResolved<'_, '_>,
        cand: [u64; 4],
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
            eval_dict_codes_mask(codes, view, cand, |c| c == code)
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
                    out = child.eval_block_mask(views, out)?;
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
                    let m = child.eval_block_mask(views, remaining)?;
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
            Self::Not(child) => Ok(mask_not(child.eval_block_mask(views, cand)?, cand)),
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
            Self::EqPlain(idx, rhs) => {
                Ok(eval_slot_mask(cand, |slot| rhs_eq(views, *idx, slot, rhs)))
            }
            Self::NotEqPlain(idx, rhs) => {
                Ok(eval_slot_mask(cand, |slot| !rhs_eq(views, *idx, slot, rhs)))
            }
            Self::InPlain(idx, vals) => Ok(eval_slot_mask(cand, |slot| {
                vals.iter().any(|rhs| rhs_eq(views, *idx, slot, rhs))
            })),
            Self::CmpPlain(idx, op, rhs) => Ok(eval_slot_mask(cand, |slot| {
                rhs_cmp(views, *idx, slot, rhs).is_some_and(|ord| cmp_matches(ord, *op))
            })),
            Self::EqStr(idx, r) => {
                let Some(view) = view_at(views, *idx) else {
                    return Ok([0; 4]);
                };
                Ok(self.eval_eq_str_mask(view, r, cand))
            }
            Self::NotEqStr(idx, r) => {
                let Some(view) = view_at(views, *idx) else {
                    return Ok(cand);
                };
                let eq = self.eval_eq_str_mask(view, r, cand);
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
                        let codes_list = &r.codes;
                        Ok(eval_dict_codes_mask(codes, view, cand, |code| {
                            codes_list.binary_search(&code).is_ok()
                        }))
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
                            let p = view.present_mask();
                            return Ok([
                                p[0] & cand[0],
                                p[1] & cand[1],
                                p[2] & cand[2],
                                p[3] & cand[3],
                            ]);
                        }
                        let Some(codes) = view.dict_codes() else {
                            return Ok([0; 4]);
                        };
                        let range = range.clone();
                        return Ok(eval_dict_codes_mask(codes, view, cand, |code| {
                            range.contains(&code)
                        }));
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
            let normalized: Vec<ColRhs> = values
                .iter()
                .filter(|v| !matches!(v, ScalarValue::Null))
                .filter_map(|v| normalize_rhs(v, ty))
                .collect();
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

#[inline]
fn rhs_eq(views: &[Option<ColumnBlockView<'_>>], idx: usize, slot: u8, rhs: &ColRhs) -> bool {
    let Some(view) = view_at(views, idx) else {
        return false;
    };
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

#[inline]
fn rhs_cmp(
    views: &[Option<ColumnBlockView<'_>>],
    idx: usize,
    slot: u8,
    rhs: &ColRhs,
) -> Option<std::cmp::Ordering> {
    let view = view_at(views, idx)?;
    match rhs {
        ColRhs::Int(r) => view.get_i64(slot).map(|v| v.cmp(r)),
        ColRhs::Uint(r) => view.get_u64(slot).map(|v| v.cmp(r)),
        ColRhs::Float(r) => {
            let v = view.get_f64(slot)?;
            if v.is_nan() || r.is_nan() {
                None
            } else {
                let vn = if v == 0.0 { 0.0 } else { v };
                let rn = if *r == 0.0 { 0.0 } else { *r };
                Some(vn.total_cmp(&rn))
            }
        }
        ColRhs::Str(r) => {
            if view.is_fsst() {
                None
            } else {
                view.get_str(slot).map(|v| v.cmp(r.as_slice()))
            }
        }
        ColRhs::Bool(_) => None,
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
            let matched = resolved.eval_block_mask(&views, mask)?;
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
    use crate::{AttributeType, Attributes, Collection, CollectionConfig, Document};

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
}
