//! Columnar block filter evaluation.

use std::ops::Range;
use std::sync::Arc;

use roaring::RoaringBitmap;

use izzydb_core::config::{AttrId, RowId, SegmentId, for_each_set_bit_256};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::filter::Filter;
use izzydb_core::schema::{AttributeType, CollectionSchema, ScalarValue};
use izzydb_storage::column::{CmpOp, ColumnBlockView, ColumnDict};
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
        let predicate = compile_predicate(schema, &attrs, filter);
        Some(Self {
            attrs,
            predicate,
            dict_attrs,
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
            }
            let resolved = self.compiled.predicate.resolve(&dicts);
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
                for i in indices.clone() {
                    matches[i] = Some(resolved.eval(&views, rows[i].slot()));
                }
            }
            block_idx = chunk_end;
        }
        Ok(Some(matches))
    }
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
    /// Pre-resolve string leaves against the current chunk dictionaries, producing code/range
    /// checks for dictionary-coded blocks while retaining raw comparisons for raw blocks.
    fn resolve<'d>(&self, dicts: &'d [Option<Arc<ColumnDict>>]) -> ResolvedPredicate<'d> {
        match self {
            Self::True => ResolvedPredicate::True,
            Self::False => ResolvedPredicate::False,
            Self::And(children) => ResolvedPredicate::And(
                children.iter().map(|c| c.resolve(dicts)).collect(),
            ),
            Self::Or(children) => ResolvedPredicate::Or(
                children.iter().map(|c| c.resolve(dicts)).collect(),
            ),
            Self::Not(child) => ResolvedPredicate::Not(Box::new(child.resolve(dicts))),
            Self::IsNull(idx) => ResolvedPredicate::IsNull(*idx),
            Self::IsNotNull(idx) => ResolvedPredicate::IsNotNull(*idx),
            Self::Eq(idx, ColRhs::Str(raw)) => {
                let dict = dict_ref(dicts, *idx);
                let code = dict.and_then(|d| d.find_eq(raw));
                ResolvedPredicate::EqStr(
                    *idx,
                    StrResolved {
                        raw: raw.clone(),
                        code,
                        dict,
                    },
                )
            }
            Self::Eq(idx, rhs) => ResolvedPredicate::EqPlain(*idx, rhs.clone()),
            Self::NotEq(idx, ColRhs::Str(raw)) => {
                let dict = dict_ref(dicts, *idx);
                let code = dict.and_then(|d| d.find_eq(raw));
                ResolvedPredicate::NotEqStr(
                    *idx,
                    StrResolved {
                        raw: raw.clone(),
                        code,
                        dict,
                    },
                )
            }
            Self::NotEq(idx, rhs) => ResolvedPredicate::NotEqPlain(*idx, rhs.clone()),
            Self::In(idx, vals) => {
                if vals.iter().all(|v| matches!(v, ColRhs::Str(_))) {
                    if let Some(dict) = dict_ref(dicts, *idx) {
                        let raw: Vec<Vec<u8>> = vals
                            .iter()
                            .map(|v| match v {
                                ColRhs::Str(s) => s.clone(),
                                _ => unreachable!(),
                            })
                            .collect();
                        let mut codes: Vec<u32> = raw
                            .iter()
                            .filter_map(|r| dict.find_eq(r))
                            .collect();
                        codes.sort_unstable();
                        codes.dedup();
                        ResolvedPredicate::InStr(
                            *idx,
                            StrInResolved {
                                raw,
                                codes,
                                dict: Some(dict),
                            },
                        )
                    } else {
                        ResolvedPredicate::InPlain(*idx, vals.clone())
                    }
                } else {
                    ResolvedPredicate::InPlain(*idx, vals.clone())
                }
            }
            Self::Cmp(idx, op, ColRhs::Str(raw)) => {
                let dict = dict_ref(dicts, *idx);
                let range = dict.and_then(|d| d.range_bounds(*op, raw));
                ResolvedPredicate::CmpStr(
                    *idx,
                    *op,
                    StrCmpResolved {
                        raw: raw.clone(),
                        range,
                        dict,
                    },
                )
            }
            Self::Cmp(idx, op, rhs) => ResolvedPredicate::CmpPlain(*idx, *op, rhs.clone()),
        }
    }
}

struct StrResolved<'d> {
    raw: Vec<u8>,
    code: Option<u32>,
    dict: Option<&'d ColumnDict>,
}

struct StrInResolved<'d> {
    raw: Vec<Vec<u8>>,
    codes: Vec<u32>,
    dict: Option<&'d ColumnDict>,
}

struct StrCmpResolved<'d> {
    raw: Vec<u8>,
    range: Option<Range<u32>>,
    dict: Option<&'d ColumnDict>,
}

enum ResolvedPredicate<'d> {
    True,
    False,
    And(Vec<Self>),
    Or(Vec<Self>),
    Not(Box<Self>),
    IsNull(usize),
    IsNotNull(usize),
    EqPlain(usize, ColRhs),
    NotEqPlain(usize, ColRhs),
    EqStr(usize, StrResolved<'d>),
    NotEqStr(usize, StrResolved<'d>),
    InPlain(usize, Vec<ColRhs>),
    InStr(usize, StrInResolved<'d>),
    CmpPlain(usize, CmpOp, ColRhs),
    CmpStr(usize, CmpOp, StrCmpResolved<'d>),
}

impl ResolvedPredicate<'_> {
    fn eval(&self, views: &[Option<ColumnBlockView<'_>>], slot: u8) -> bool {
        match self {
            Self::True => true,
            Self::False => false,
            Self::And(children) => children.iter().all(|c| c.eval(views, slot)),
            Self::Or(children) => children.iter().any(|c| c.eval(views, slot)),
            Self::Not(child) => !child.eval(views, slot),
            Self::IsNull(idx) => view_at(views, *idx).is_none_or(|v| !v.is_present(slot)),
            Self::IsNotNull(idx) => view_at(views, *idx).is_some_and(|v| v.is_present(slot)),
            Self::EqPlain(idx, rhs) => rhs_eq(views, *idx, slot, rhs),
            Self::NotEqPlain(idx, rhs) => !rhs_eq(views, *idx, slot, rhs),
            Self::InPlain(idx, vals) => {
                vals.iter().any(|rhs| rhs_eq(views, *idx, slot, rhs))
            }
            Self::CmpPlain(idx, op, rhs) => {
                rhs_cmp(views, *idx, slot, rhs).is_some_and(|ord| cmp_matches(ord, *op))
            }
            Self::EqStr(idx, r) => {
                view_at(views, *idx).is_some_and(|view| eq_str(view, slot, r))
            }
            Self::NotEqStr(idx, r) => {
                !view_at(views, *idx).is_some_and(|view| eq_str(view, slot, r))
            }
            Self::InStr(idx, r) => {
                view_at(views, *idx).is_some_and(|view| in_str(view, slot, r))
            }
            Self::CmpStr(idx, op, r) => {
                view_at(views, *idx).is_some_and(|view| cmp_str(view, slot, *op, r))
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
fn cmp_matches(ord: std::cmp::Ordering, op: CmpOp) -> bool {
    match op {
        CmpOp::Lt => ord == std::cmp::Ordering::Less,
        CmpOp::Lte => ord != std::cmp::Ordering::Greater,
        CmpOp::Gt => ord == std::cmp::Ordering::Greater,
        CmpOp::Gte => ord != std::cmp::Ordering::Less,
    }
}

#[inline]
fn eq_str(view: &ColumnBlockView<'_>, slot: u8, r: &StrResolved<'_>) -> bool {
    if view.is_dict() {
        r.dict.is_some()
            && r.code.is_some()
            && view.is_present(slot)
            && view.get_dict_code(slot) == r.code
    } else {
        view.get_str(slot) == Some(r.raw.as_slice())
    }
}

#[inline]
fn in_str(view: &ColumnBlockView<'_>, slot: u8, r: &StrInResolved<'_>) -> bool {
    if view.is_dict() {
        r.dict.is_some()
            && view.is_present(slot)
            && view
                .get_dict_code(slot)
                .is_some_and(|code| r.codes.binary_search(&code).is_ok())
    } else {
        r.raw
            .iter()
            .any(|raw| view.get_str(slot) == Some(raw.as_slice()))
    }
}

#[inline]
fn cmp_str(
    view: &ColumnBlockView<'_>,
    slot: u8,
    op: CmpOp,
    r: &StrCmpResolved<'_>,
) -> bool {
    if view.is_dict() {
        if !view.is_present(slot) {
            return false;
        }
        if let Some(range) = &r.range {
            return view
                .get_dict_code(slot)
                .is_some_and(|code| range.contains(&code));
        }
        let Some(dict) = r.dict else {
            return false;
        };
        let Some(code) = view.get_dict_code(slot) else {
            return false;
        };
        let Some(entry) = dict.get(code) else {
            return false;
        };
        cmp_matches(entry.cmp(r.raw.as_slice()), op)
    } else {
        view.get_str(slot)
            .is_some_and(|value| cmp_matches(value.cmp(r.raw.as_slice()), op))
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
        ColRhs::Str(r) => view.get_str(slot) == Some(r.as_slice()),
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
        ColRhs::Str(r) => view.get_str(slot).map(|v| v.cmp(r.as_slice())),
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
        }
        let resolved = compiled.predicate.resolve(&dicts);
        for bi in block_idx..chunk_end {
            for (ai, view) in views.iter_mut().enumerate() {
                let opt_slice = &slices[ai * num_blocks + bi];
                *view = opt_slice
                    .as_ref()
                    .map(|s| ColumnBlockView::parse(s))
                    .transpose()?;
            }
            ensure_dicts_present(&views, &dicts)?;
            let (blk, mask) = by_block[bi];
            for_each_set_bit_256(&mask, |slot| {
                if resolved.eval(&views, slot) {
                    out.insert((blk << 8) | (slot as u32));
                }
            });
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
