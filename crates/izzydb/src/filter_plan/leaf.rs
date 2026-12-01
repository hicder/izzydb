//! Compiled predicates evaluated directly over leaf-colocated scalar columns and summaries.

#[cfg(test)]
use std::cmp::Ordering;

use izzydb_core::filter::Filter;
use izzydb_core::schema::{AttributeType, CollectionSchema, ColumnStorage, ScalarValue};
#[cfg(test)]
use izzydb_storage::leaf_attrs::LeafAttrValue;
use izzydb_storage::leaf_attrs::{
    f64_ordered_bits, AttrSummary, LeafAttrColumnView, LeafAttrSpec, LeafAttrView, NodeSummary,
};

/// Evaluate a filter against leaf-colocated attribute columns.
///
/// The filter is compiled once into a dense predicate referencing positions in the storage
/// leaf-attribute spec list, so per-slot evaluation performs no name lookup and no allocation.
///
/// ```text
/// Filter::And([Lt("score", 10.0), Eq("in_stock", true)])
///   -> And([Cmp(0, Lt, Float(10.0)), Eq(1, Bool(true))])
/// ```
#[derive(Debug)]
pub(crate) struct LeafAttrFilter {
    /// Leaf attribute specs in dense column order.
    specs: Vec<LeafAttrSpec>,
    /// Compiled predicate indexing into `specs`.
    predicate: LeafPredicate,
}

impl LeafAttrFilter {
    /// Compile `filter` against `schema` and the storage spec list.
    pub(crate) fn new(
        schema: &CollectionSchema,
        specs: Vec<LeafAttrSpec>,
        filter: &Filter,
    ) -> Option<Self> {
        if crate::columns::force_row_fallback_enabled() || !leaf_filter_eligible(schema, filter) {
            return None;
        }
        let predicate = compile_predicate(schema, &specs, filter);
        Some(Self { specs, predicate })
    }

    /// Evaluate the predicate for `slot`.
    #[cfg(test)]
    #[inline]
    pub(crate) fn eval(&self, view: &LeafAttrView<'_>, slot: usize) -> bool {
        self.predicate.eval(&self.specs, view, slot)
    }

    /// Intersect `mask_buf` bitmask words with the predicate evaluated across `view`.
    ///
    /// Bits at or beyond `view.slot_cap()` are cleared. Returns `true` when at least one
    /// bit remains set in `mask_buf`.
    #[inline]
    pub(crate) fn and_mask(&self, view: &LeafAttrView<'_>, mask_buf: &mut [u64]) -> bool {
        let slot_cap = view.slot_cap();
        let words = slot_cap.div_ceil(64).min(mask_buf.len());
        if slot_cap == 0 || words == 0 {
            mask_buf.fill(0);
            return false;
        }
        let tail = slot_cap & 63;
        if tail != 0 {
            mask_buf[words - 1] &= (1u64 << tail) - 1;
        }
        mask_buf[words..].fill(0);
        if mask_buf[..words].iter().all(|&w| w == 0) {
            return false;
        }
        let active = MaskScratch::from_slice(&mask_buf[..words]);
        self.predicate
            .eval_mask(&self.specs, view, active.as_slice(words), &mut mask_buf[..words]);
        mask_buf[..words].iter().any(|&w| w != 0)
    }

    /// Conservative test: return `false` only when no row in the subtree can match.
    #[inline]
    pub(crate) fn may_match(&self, summary: &NodeSummary) -> bool {
        self.predicate.may_match(&self.specs, summary)
    }

    /// Returns `false` when a negation makes every summary test return `true`, so callers can
    /// avoid paying the traversal overhead for no possible pruning.
    #[inline]
    pub(crate) fn can_prune_summaries(&self) -> bool {
        self.predicate.prunable()
    }
}

/// Returns `true` when every attribute in `filter` is a fixed-width inline scalar.
pub(crate) fn leaf_filter_eligible(schema: &CollectionSchema, filter: &Filter) -> bool {
    let eligible = |attr: &str| {
        schema.get_by_name(attr).is_some_and(|e| {
            e.storage == ColumnStorage::Inline
                && e.filterable
                && LeafAttrSpec::is_supported(e.attr_type)
        })
    };
    match filter {
        Filter::And(children) | Filter::Or(children) => {
            !children.is_empty() && children.iter().all(|c| leaf_filter_eligible(schema, c))
        }
        Filter::Not(child) => leaf_filter_eligible(schema, child),
        Filter::Eq(a, _)
        | Filter::NotEq(a, _)
        | Filter::In(a, _)
        | Filter::NotIn(a, _)
        | Filter::IsNull(a)
        | Filter::IsNotNull(a)
        | Filter::Gt(a, _)
        | Filter::Gte(a, _)
        | Filter::Lt(a, _)
        | Filter::Lte(a, _) => eligible(a),
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CmpOp {
    Lt,
    Lte,
    Gt,
    Gte,
}

#[derive(Debug, Clone)]
enum LeafRhs {
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
}

impl LeafRhs {
    #[inline]
    fn ordered_u64(&self) -> u64 {
        match self {
            Self::Bool(v) => u64::from(*v),
            Self::Int(v) => (*v as u64) ^ (1u64 << 63),
            Self::Uint(v) => *v,
            Self::Float(v) => f64_ordered_bits(*v),
        }
    }

    #[cfg(test)]
    #[inline]
    fn matches(&self, value: LeafAttrValue) -> bool {
        match (self, value) {
            (Self::Bool(a), LeafAttrValue::Bool(b)) => *a == b,
            (Self::Int(a), LeafAttrValue::Int(b)) => *a == b,
            (Self::Uint(a), LeafAttrValue::Uint(b)) => *a == b,
            (Self::Float(a), LeafAttrValue::Float(b)) => {
                !a.is_nan() && !b.is_nan() && *a == b
            }
            _ => false,
        }
    }

    #[cfg(test)]
    #[inline]
    fn compare_value(&self, value: LeafAttrValue) -> Option<Ordering> {
        match (self, value) {
            (Self::Int(a), LeafAttrValue::Int(b)) => Some(b.cmp(a)),
            (Self::Uint(a), LeafAttrValue::Uint(b)) => Some(b.cmp(a)),
            (Self::Float(a), LeafAttrValue::Float(b)) => {
                if a.is_nan() || b.is_nan() {
                    None
                } else {
                    let an = if *a == 0.0 { 0.0 } else { *a };
                    let bn = if b == 0.0 { 0.0 } else { b };
                    Some(bn.total_cmp(&an))
                }
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
enum LeafPredicate {
    True,
    False,
    And(Vec<Self>),
    Or(Vec<Self>),
    Not(Box<Self>),
    IsNull(usize),
    IsNotNull(usize),
    Eq(usize, LeafRhs),
    NotEq(usize, LeafRhs),
    In(usize, Vec<LeafRhs>),
    Cmp(usize, CmpOp, LeafRhs),
}

impl LeafPredicate {
    fn prunable(&self) -> bool {
        match self {
            Self::True | Self::False | Self::IsNull(_) | Self::IsNotNull(_) | Self::Eq(_, _)
            | Self::NotEq(_, _) | Self::In(_, _) | Self::Cmp(_, _, _) => true,
            Self::And(children) | Self::Or(children) => {
                children.iter().all(|child| child.prunable())
            }
            Self::Not(_) => false,
        }
    }

    #[cfg(test)]
    fn eval(&self, specs: &[LeafAttrSpec], view: &LeafAttrView<'_>, slot: usize) -> bool {
        match self {
            Self::True => true,
            Self::False => false,
            Self::And(children) => children.iter().all(|c| c.eval(specs, view, slot)),
            Self::Or(children) => children.iter().any(|c| c.eval(specs, view, slot)),
            Self::Not(child) => !child.eval(specs, view, slot),
            Self::IsNull(idx) => value_at(specs, view, *idx, slot).is_none(),
            Self::IsNotNull(idx) => value_at(specs, view, *idx, slot).is_some(),
            Self::Eq(idx, rhs) => value_at(specs, view, *idx, slot)
                .is_some_and(|value| rhs.matches(value)),
            Self::NotEq(idx, rhs) => !value_at(specs, view, *idx, slot)
                .is_some_and(|value| rhs.matches(value)),
            Self::In(idx, vals) => value_at(specs, view, *idx, slot)
                .is_some_and(|value| vals.iter().any(|rhs| rhs.matches(value))),
            Self::Cmp(idx, op, rhs) => value_at(specs, view, *idx, slot)
                .and_then(|value| rhs.compare_value(value))
                .is_some_and(|ord| match op {
                    CmpOp::Lt => ord == Ordering::Less,
                    CmpOp::Lte => ord != Ordering::Greater,
                    CmpOp::Gt => ord == Ordering::Greater,
                    CmpOp::Gte => ord != Ordering::Less,
                }),
        }
    }

    fn eval_mask(
        &self,
        specs: &[LeafAttrSpec],
        view: &LeafAttrView<'_>,
        active: &[u64],
        out: &mut [u64],
    ) {
        let words = active.len();
        debug_assert_eq!(out.len(), words);
        match self {
            Self::True => out.copy_from_slice(active),
            Self::False => out.fill(0),
            Self::And(children) => match children.as_slice() {
                [] => out.copy_from_slice(active),
                [only] => only.eval_mask(specs, view, active, out),
                [first, rest @ ..] => {
                    first.eval_mask(specs, view, active, out);
                    let mut cur = MaskScratch::zeroed(words);
                    for child in rest {
                        if out.iter().all(|&w| w == 0) {
                            break;
                        }
                        cur.as_mut_slice(words).copy_from_slice(out);
                        child.eval_mask(specs, view, cur.as_slice(words), out);
                    }
                }
            },
            Self::Or(children) => match children.as_slice() {
                [] => out.fill(0),
                [only] => only.eval_mask(specs, view, active, out),
                [first, rest @ ..] => {
                    first.eval_mask(specs, view, active, out);
                    let mut rem = MaskScratch::zeroed(words);
                    let rem_slice = rem.as_mut_slice(words);
                    for w in 0..words {
                        rem_slice[w] = active[w] & !out[w];
                    }
                    let mut tmp = MaskScratch::zeroed(words);
                    for child in rest {
                        let rem_ref = rem.as_slice(words);
                        if rem_ref.iter().all(|&w| w == 0) {
                            break;
                        }
                        let tmp_slice = tmp.as_mut_slice(words);
                        child.eval_mask(specs, view, rem_ref, tmp_slice);
                        let rem_mut = rem.as_mut_slice(words);
                        for w in 0..words {
                            out[w] |= tmp_slice[w];
                            rem_mut[w] &= !tmp_slice[w];
                        }
                    }
                }
            },
            Self::Not(child) => {
                let mut tmp = MaskScratch::zeroed(words);
                let tmp_slice = tmp.as_mut_slice(words);
                child.eval_mask(specs, view, active, tmp_slice);
                for w in 0..words {
                    out[w] = active[w] & !tmp_slice[w];
                }
            }
            Self::IsNull(idx) => match column_for(specs, view, *idx) {
                None => out.copy_from_slice(active),
                Some(col) => {
                    for w in 0..words {
                        out[w] = active[w] & !col.present_word(w);
                    }
                }
            },
            Self::IsNotNull(idx) => match column_for(specs, view, *idx) {
                None => out.fill(0),
                Some(col) => {
                    for w in 0..words {
                        out[w] = active[w] & col.present_word(w);
                    }
                }
            },
            Self::Eq(idx, rhs) => match column_for(specs, view, *idx) {
                None => out.fill(0),
                Some(col) => eval_col_cmp(col, active, MaskOp::Eq, rhs, out),
            },
            Self::NotEq(idx, rhs) => match column_for(specs, view, *idx) {
                None => out.copy_from_slice(active),
                Some(col) => {
                    let mut eq_tmp = MaskScratch::zeroed(words);
                    let eq_slice = eq_tmp.as_mut_slice(words);
                    eval_col_cmp(col, active, MaskOp::Eq, rhs, eq_slice);
                    for w in 0..words {
                        out[w] = active[w] & !eq_slice[w];
                    }
                }
            },
            Self::In(idx, vals) => match column_for(specs, view, *idx) {
                None => out.fill(0),
                Some(col) => eval_col_in(col, active, vals, out),
            },
            Self::Cmp(idx, op, rhs) => match column_for(specs, view, *idx) {
                None => out.fill(0),
                Some(col) => eval_col_cmp(col, active, MaskOp::from(*op), rhs, out),
            },
        }
    }

    fn may_match(&self, specs: &[LeafAttrSpec], summary: &NodeSummary) -> bool {
        if !summary.complete {
            return true;
        }
        match self {
            Self::True => true,
            Self::False => false,
            Self::And(children) => children.iter().all(|c| c.may_match(specs, summary)),
            Self::Or(children) => children.iter().any(|c| c.may_match(specs, summary)),
            // A negation can match any subtree that contains a row failing the inner
            // predicate; without per-subtree counts it is never safe to prune.
            Self::Not(_) => true,
            Self::IsNull(idx) => {
                let Some(attr) = summary.attr(specs[*idx].attr_id) else {
                    return true;
                };
                attr.present_count < summary.row_count()
            }
            Self::IsNotNull(idx) => {
                let Some(attr) = summary.attr(specs[*idx].attr_id) else {
                    return true;
                };
                attr.present_count > 0
            }
            Self::Eq(idx, rhs) => eq_may_match(specs, summary, *idx, rhs),
            Self::NotEq(_, _) => true,
            Self::In(idx, vals) => vals
                .iter()
                .any(|rhs| eq_may_match(specs, summary, *idx, rhs)),
            Self::Cmp(idx, op, rhs) => cmp_may_match(specs, summary, *idx, *op, rhs),
        }
    }
}

#[cfg(test)]
#[inline]
fn value_at(
    specs: &[LeafAttrSpec],
    view: &LeafAttrView<'_>,
    idx: usize,
    slot: usize,
) -> Option<LeafAttrValue> {
    let spec = specs.get(idx)?;
    view.column(spec.attr_id)?.value_at(slot)
}

#[inline]
fn column_for<'a>(
    specs: &[LeafAttrSpec],
    view: &'a LeafAttrView<'a>,
    idx: usize,
) -> Option<&'a LeafAttrColumnView<'a>> {
    let spec = specs.get(idx)?;
    view.column(spec.attr_id)
}

fn eq_may_match(
    specs: &[LeafAttrSpec],
    summary: &NodeSummary,
    idx: usize,
    rhs: &LeafRhs,
) -> bool {
    let Some(attr) = summary.attr(specs[idx].attr_id) else {
        return true;
    };
    if attr.present_count == 0 {
        return false;
    }
    let v = rhs.ordered_u64();
    if attr.has_values && (v < attr.min || v > attr.max) {
        return false;
    }
    (attr.bits & (1u64 << (izzydb_storage::leaf_attrs::mix64(v) & 63))) != 0
}

fn cmp_may_match(
    specs: &[LeafAttrSpec],
    summary: &NodeSummary,
    idx: usize,
    op: CmpOp,
    rhs: &LeafRhs,
) -> bool {
    let Some(attr): Option<&AttrSummary> = summary.attr(specs[idx].attr_id) else {
        return true;
    };
    if attr.present_count == 0 {
        return false;
    }
    if !attr.has_values {
        return true;
    }
    let v = rhs.ordered_u64();
    match op {
        CmpOp::Lt => attr.min < v,
        CmpOp::Lte => attr.min <= v,
        CmpOp::Gt => attr.max > v,
        CmpOp::Gte => attr.max >= v,
    }
}

fn compile_predicate(
    schema: &CollectionSchema,
    specs: &[LeafAttrSpec],
    filter: &Filter,
) -> LeafPredicate {
    match filter {
        Filter::And(children) => LeafPredicate::And(
            children
                .iter()
                .map(|c| compile_predicate(schema, specs, c))
                .collect(),
        ),
        Filter::Or(children) => LeafPredicate::Or(
            children
                .iter()
                .map(|c| compile_predicate(schema, specs, c))
                .collect(),
        ),
        Filter::Not(child) => {
            LeafPredicate::Not(Box::new(compile_predicate(schema, specs, child)))
        }
        Filter::IsNull(attr) => slot_for(schema, specs, attr)
            .map_or(LeafPredicate::True, |(idx, _)| LeafPredicate::IsNull(idx)),
        Filter::IsNotNull(attr) => slot_for(schema, specs, attr)
            .map_or(LeafPredicate::False, |(idx, _)| {
                LeafPredicate::IsNotNull(idx)
            }),
        Filter::Eq(attr, rhs) | Filter::NotEq(attr, rhs) => {
            let is_not = matches!(filter, Filter::NotEq(_, _));
            let Some((idx, ty)) = slot_for(schema, specs, attr) else {
                return if is_not {
                    LeafPredicate::True
                } else {
                    LeafPredicate::False
                };
            };
            if matches!(rhs, ScalarValue::Null) {
                return if is_not {
                    LeafPredicate::IsNotNull(idx)
                } else {
                    LeafPredicate::IsNull(idx)
                };
            }
            match normalize_rhs(rhs, ty) {
                Some(rhs) if is_not => LeafPredicate::NotEq(idx, rhs),
                Some(rhs) => LeafPredicate::Eq(idx, rhs),
                None if is_not => LeafPredicate::True,
                None => LeafPredicate::False,
            }
        }
        Filter::In(attr, values) | Filter::NotIn(attr, values) => {
            let is_not = matches!(filter, Filter::NotIn(_, _));
            let Some((idx, ty)) = slot_for(schema, specs, attr) else {
                return if is_not {
                    LeafPredicate::True
                } else {
                    LeafPredicate::False
                };
            };
            let has_null = values.iter().any(|v| matches!(v, ScalarValue::Null));
            let normalized: Vec<LeafRhs> = values
                .iter()
                .filter(|v| !matches!(v, ScalarValue::Null))
                .filter_map(|v| normalize_rhs(v, ty))
                .collect();
            let pred = if has_null {
                LeafPredicate::Or(vec![
                    LeafPredicate::IsNull(idx),
                    LeafPredicate::In(idx, normalized),
                ])
            } else {
                LeafPredicate::In(idx, normalized)
            };
            if is_not {
                LeafPredicate::Not(Box::new(pred))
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
            let Some((idx, ty)) = slot_for(schema, specs, attr) else {
                return LeafPredicate::False;
            };
            normalize_rhs(rhs, ty).map_or(LeafPredicate::False, |rhs| {
                LeafPredicate::Cmp(idx, op, rhs)
            })
        }
        _ => LeafPredicate::False,
    }
}

fn slot_for(
    schema: &CollectionSchema,
    specs: &[LeafAttrSpec],
    attr: &str,
) -> Option<(usize, AttributeType)> {
    let entry = schema.get_by_name(attr)?;
    let idx = specs
        .binary_search_by_key(&entry.id, |spec| spec.attr_id)
        .ok()?;
    Some((idx, entry.attr_type))
}

fn normalize_rhs(value: &ScalarValue, ty: AttributeType) -> Option<LeafRhs> {
    match (ty, value) {
        (AttributeType::Bool, ScalarValue::Bool(v)) => Some(LeafRhs::Bool(*v)),
        (AttributeType::Int, ScalarValue::Int(v)) => Some(LeafRhs::Int(*v)),
        (AttributeType::Uint, ScalarValue::Uint(v)) => Some(LeafRhs::Uint(*v)),
        (AttributeType::Float, ScalarValue::Float(v)) if !v.is_nan() => Some(LeafRhs::Float(*v)),
        _ => None,
    }
}

/// Inline stack scratch buffer for typical leaf sizes (`<= 1024` slots = `16` words),
/// falling back to heap allocation only for oversized leaves.
enum MaskScratch {
    Stack([u64; 16]),
    Heap(Vec<u64>),
}

impl MaskScratch {
    #[inline]
    fn zeroed(words: usize) -> Self {
        if words <= 16 {
            Self::Stack([0u64; 16])
        } else {
            Self::Heap(vec![0u64; words])
        }
    }

    #[inline]
    fn from_slice(src: &[u64]) -> Self {
        if src.len() <= 16 {
            let mut buf = [0u64; 16];
            buf[..src.len()].copy_from_slice(src);
            Self::Stack(buf)
        } else {
            Self::Heap(src.to_vec())
        }
    }

    #[inline]
    fn as_slice(&self, len: usize) -> &[u64] {
        match self {
            Self::Stack(buf) => &buf[..len],
            Self::Heap(buf) => &buf[..len],
        }
    }

    #[inline]
    fn as_mut_slice(&mut self, len: usize) -> &mut [u64] {
        match self {
            Self::Stack(buf) => &mut buf[..len],
            Self::Heap(buf) => &mut buf[..len],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MaskOp {
    Eq,
    Lt,
    Lte,
    Gt,
    Gte,
}

impl From<CmpOp> for MaskOp {
    #[inline]
    fn from(op: CmpOp) -> Self {
        match op {
            CmpOp::Lt => Self::Lt,
            CmpOp::Lte => Self::Lte,
            CmpOp::Gt => Self::Gt,
            CmpOp::Gte => Self::Gte,
        }
    }
}

#[inline]
fn compute_eff_active(
    col: &LeafAttrColumnView<'_>,
    active: &[u64],
    eff: &mut [u64],
) -> bool {
    let mut any = false;
    for w in 0..active.len() {
        let bits = active[w] & col.present_word(w);
        eff[w] = bits;
        any |= bits != 0;
    }
    any
}

#[inline]
fn max_delta_for_width(width: u8) -> u64 {
    match width {
        0 => 0,
        1 => u8::MAX as u64,
        2 => u16::MAX as u64,
        4 => u32::MAX as u64,
        _ => u64::MAX,
    }
}

#[inline]
fn read_delta_at(deltas: &[u8], width: u8, slot: usize) -> u64 {
    match width {
        0 => 0,
        1 => deltas[slot] as u64,
        2 => u16::from_le_bytes(deltas[slot * 2..(slot + 1) * 2].try_into().unwrap()) as u64,
        4 => u32::from_le_bytes(deltas[slot * 4..(slot + 1) * 4].try_into().unwrap()) as u64,
        8 => u64::from_le_bytes(deltas[slot * 8..(slot + 1) * 8].try_into().unwrap()),
        _ => 0,
    }
}

#[inline]
fn cmp_ord<T: Ord>(lhs: T, rhs: T, op: MaskOp) -> bool {
    match op {
        MaskOp::Eq => lhs == rhs,
        MaskOp::Lt => lhs < rhs,
        MaskOp::Lte => lhs <= rhs,
        MaskOp::Gt => lhs > rhs,
        MaskOp::Gte => lhs >= rhs,
    }
}

#[inline]
fn cmp_f64_op(lhs: f64, rhs: f64, op: MaskOp) -> bool {
    !lhs.is_nan()
        && !rhs.is_nan()
        && match op {
            MaskOp::Eq => lhs == rhs,
            MaskOp::Lt => lhs < rhs,
            MaskOp::Lte => lhs <= rhs,
            MaskOp::Gt => lhs > rhs,
            MaskOp::Gte => lhs >= rhs,
        }
}

fn eval_col_cmp(
    col: &LeafAttrColumnView<'_>,
    active: &[u64],
    op: MaskOp,
    rhs: &LeafRhs,
    out: &mut [u64],
) {
    let words = active.len();
    let mut eff_buf = MaskScratch::zeroed(words);
    let eff = eff_buf.as_mut_slice(words);
    if !compute_eff_active(col, active, eff) {
        out.fill(0);
        return;
    }

    match (col.attr_type, rhs) {
        (AttributeType::Bool, LeafRhs::Bool(target)) => {
            if op != MaskOp::Eq {
                out.fill(0);
                return;
            }
            for w in 0..words {
                let b = col.bool_word(w).unwrap_or(0);
                out[w] = eff[w] & if *target { b } else { !b };
            }
        }
        (AttributeType::Int, LeafRhs::Int(rhs_val)) => {
            let Some((base, width, deltas)) = col.int_parts() else {
                out.fill(0);
                return;
            };
            eval_int_cmp(base, width, deltas, eff, *rhs_val, op, out);
        }
        (AttributeType::Uint, LeafRhs::Uint(rhs_val)) => {
            let Some((base, width, deltas)) = col.uint_parts() else {
                out.fill(0);
                return;
            };
            eval_uint_cmp(base, width, deltas, eff, *rhs_val, op, out);
        }
        (AttributeType::Float, LeafRhs::Float(rhs_val)) => {
            let Some((is_f32, payload)) = col.float_bytes() else {
                out.fill(0);
                return;
            };
            if rhs_val.is_nan() {
                out.fill(0);
                return;
            }
            if is_f32 {
                eval_f32_cmp(payload, eff, *rhs_val, op, out);
            } else {
                eval_f64_cmp(payload, eff, *rhs_val, op, out);
            }
        }
        _ => out.fill(0),
    }
}

fn eval_delta_diff_cmp(
    deltas: &[u8],
    width: u8,
    eff: &[u64],
    diff: i128,
    op: MaskOp,
    out: &mut [u64],
) {
    let max_d = max_delta_for_width(width) as i128;
    if diff < 0 {
        match op {
            MaskOp::Gt | MaskOp::Gte => out.copy_from_slice(eff),
            MaskOp::Eq | MaskOp::Lt | MaskOp::Lte => out.fill(0),
        }
        return;
    }
    if diff > max_d {
        match op {
            MaskOp::Lt | MaskOp::Lte => out.copy_from_slice(eff),
            MaskOp::Eq | MaskOp::Gt | MaskOp::Gte => out.fill(0),
        }
        return;
    }
    let target = diff as u64;
    match width {
        0 => {
            if matches!(op, MaskOp::Eq | MaskOp::Lte | MaskOp::Gte) {
                out.copy_from_slice(eff);
            } else {
                out.fill(0);
            }
        }
        1 => eval_u8_cmp(deltas, eff, target as u8, op, out),
        2 => eval_u16_cmp(deltas, eff, target as u16, op, out),
        4 => eval_u32_cmp(deltas, eff, target as u32, op, out),
        _ => unreachable!("width >= 8 uses direct 64-bit evaluator"),
    }
}

fn eval_int_cmp(
    base: i64,
    width: u8,
    deltas: &[u8],
    eff: &[u64],
    rhs: i64,
    op: MaskOp,
    out: &mut [u64],
) {
    let max_d = max_delta_for_width(width);
    let no_wrap = width < 8 && (base as i128) + (max_d as i128) <= i64::MAX as i128;
    if no_wrap {
        let diff = (rhs as i128) - (base as i128);
        eval_delta_diff_cmp(deltas, width, eff, diff, op, out);
        return;
    }
    if width == 8 {
        eval_i64_w8_cmp(deltas, base, eff, rhs, op, out);
        return;
    }
    for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
        let mut bits = act;
        let mut res = 0u64;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let slot = (w << 6) | bit;
            let v = base.wrapping_add(read_delta_at(deltas, width, slot) as i64);
            if cmp_ord(v, rhs, op) {
                res |= 1u64 << bit;
            }
        }
        *out_ref = res;
    }
}

fn eval_uint_cmp(
    base: u64,
    width: u8,
    deltas: &[u8],
    eff: &[u64],
    rhs: u64,
    op: MaskOp,
    out: &mut [u64],
) {
    let max_d = max_delta_for_width(width);
    let no_wrap = width < 8 && base.checked_add(max_d).is_some();
    if no_wrap {
        let diff = (rhs as i128) - (base as i128);
        eval_delta_diff_cmp(deltas, width, eff, diff, op, out);
        return;
    }
    if width == 8 {
        eval_u64_w8_cmp(deltas, base, eff, rhs, op, out);
        return;
    }
    for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
        let mut bits = act;
        let mut res = 0u64;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let slot = (w << 6) | bit;
            let v = base.wrapping_add(read_delta_at(deltas, width, slot));
            if cmp_ord(v, rhs, op) {
                res |= 1u64 << bit;
            }
        }
        *out_ref = res;
    }
}

fn eval_col_in(
    col: &LeafAttrColumnView<'_>,
    active: &[u64],
    vals: &[LeafRhs],
    out: &mut [u64],
) {
    if vals.is_empty() {
        out.fill(0);
        return;
    }
    if let [single] = vals {
        eval_col_cmp(col, active, MaskOp::Eq, single, out);
        return;
    }
    let words = active.len();
    let mut eff_buf = MaskScratch::zeroed(words);
    let eff = eff_buf.as_mut_slice(words);
    if !compute_eff_active(col, active, eff) {
        out.fill(0);
        return;
    }

    match col.attr_type {
        AttributeType::Bool => {
            let has_t = vals.iter().any(|v| matches!(v, LeafRhs::Bool(true)));
            let has_f = vals.iter().any(|v| matches!(v, LeafRhs::Bool(false)));
            match (has_t, has_f) {
                (true, true) => out.copy_from_slice(eff),
                (false, false) => out.fill(0),
                (true, false) => {
                    for w in 0..words {
                        out[w] = eff[w] & col.bool_word(w).unwrap_or(0);
                    }
                }
                (false, true) => {
                    for w in 0..words {
                        out[w] = eff[w] & !col.bool_word(w).unwrap_or(0);
                    }
                }
            }
        }
        AttributeType::Int => {
            let Some((base, width, deltas)) = col.int_parts() else {
                out.fill(0);
                return;
            };
            let max_d = max_delta_for_width(width);
            if width < 8 && (base as i128) + (max_d as i128) <= i64::MAX as i128 {
                let mut targets: Vec<u32> = vals
                    .iter()
                    .filter_map(|v| match v {
                        LeafRhs::Int(x) => {
                            let d = (*x as i128) - (base as i128);
                            if d >= 0 && d <= max_d as i128 {
                                Some(d as u32)
                            } else {
                                None
                            }
                        }
                        _ => None,
                    })
                    .collect();
                targets.sort_unstable();
                targets.dedup();
                eval_delta_in_mask(deltas, width, eff, &targets, out);
            } else {
                let mut targets: Vec<i64> = vals
                    .iter()
                    .filter_map(|v| match v {
                        LeafRhs::Int(x) => Some(*x),
                        _ => None,
                    })
                    .collect();
                targets.sort_unstable();
                targets.dedup();
                eval_i64_in_mask(deltas, base, width, eff, &targets, out);
            }
        }
        AttributeType::Uint => {
            let Some((base, width, deltas)) = col.uint_parts() else {
                out.fill(0);
                return;
            };
            let max_d = max_delta_for_width(width);
            if width < 8 && base.checked_add(max_d).is_some() {
                let mut targets: Vec<u32> = vals
                    .iter()
                    .filter_map(|v| match v {
                        LeafRhs::Uint(x) => {
                            let d = (*x as i128) - (base as i128);
                            if d >= 0 && d <= max_d as i128 {
                                Some(d as u32)
                            } else {
                                None
                            }
                        }
                        _ => None,
                    })
                    .collect();
                targets.sort_unstable();
                targets.dedup();
                eval_delta_in_mask(deltas, width, eff, &targets, out);
            } else {
                let mut targets: Vec<u64> = vals
                    .iter()
                    .filter_map(|v| match v {
                        LeafRhs::Uint(x) => Some(*x),
                        _ => None,
                    })
                    .collect();
                targets.sort_unstable();
                targets.dedup();
                eval_u64_in_mask(deltas, base, width, eff, &targets, out);
            }
        }
        AttributeType::Float => {
            let Some((is_f32, payload)) = col.float_bytes() else {
                out.fill(0);
                return;
            };
            let targets: Vec<f64> = vals
                .iter()
                .filter_map(|v| match v {
                    LeafRhs::Float(x) if !x.is_nan() => Some(*x),
                    _ => None,
                })
                .collect();
            if targets.is_empty() {
                out.fill(0);
                return;
            }
            if is_f32 {
                eval_f32_in_mask(payload, eff, &targets, out);
            } else {
                eval_f64_in_mask(payload, eff, &targets, out);
            }
        }
        _ => out.fill(0),
    }
}

fn eval_delta_in_mask(deltas: &[u8], width: u8, eff: &[u64], targets: &[u32], out: &mut [u64]) {
    if targets.is_empty() {
        out.fill(0);
        return;
    }
    if targets.len() == 1 {
        let t = targets[0];
        match width {
            0 => out.copy_from_slice(eff),
            1 => eval_u8_cmp(deltas, eff, t as u8, MaskOp::Eq, out),
            2 => eval_u16_cmp(deltas, eff, t as u16, MaskOp::Eq, out),
            4 => eval_u32_cmp(deltas, eff, t, MaskOp::Eq, out),
            _ => unreachable!(),
        }
        return;
    }
    match width {
        0 => out.copy_from_slice(eff),
        1 => eval_u8_in(deltas, eff, targets, out),
        2 => eval_u16_in(deltas, eff, targets, out),
        4 => eval_u32_in(deltas, eff, targets, out),
        _ => unreachable!(),
    }
}

macro_rules! impl_scalar_active_word_cmp {
    ($fn_name:ident, $elem:ty, $byte_len:expr, $decode:expr, $cmp:expr) => {
        fn $fn_name(bytes: &[u8], eff: &[u64], rhs: $elem, op: MaskOp, out: &mut [u64]) {
            for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
                let mut bits = act;
                let mut res = 0u64;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let slot = (w << 6) | bit;
                    let off = slot * $byte_len;
                    let v = $decode(&bytes[off..off + $byte_len]);
                    if $cmp(v, rhs, op) {
                        res |= 1u64 << bit;
                    }
                }
                *out_ref = res;
            }
        }
    };
}

impl_scalar_active_word_cmp!(
    eval_u8_scalar,
    u8,
    1,
    |s: &[u8]| s[0],
    |a: u8, b: u8, op: MaskOp| cmp_ord(a, b, op)
);
impl_scalar_active_word_cmp!(
    eval_u16_scalar,
    u16,
    2,
    |s: &[u8]| u16::from_le_bytes(s.try_into().unwrap()),
    |a: u16, b: u16, op: MaskOp| cmp_ord(a, b, op)
);
impl_scalar_active_word_cmp!(
    eval_u32_scalar,
    u32,
    4,
    |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap()),
    |a: u32, b: u32, op: MaskOp| cmp_ord(a, b, op)
);
impl_scalar_active_word_cmp!(
    eval_f32_scalar,
    f64,
    4,
    |s: &[u8]| f32::from_le_bytes(s.try_into().unwrap()) as f64,
    cmp_f64_op
);
impl_scalar_active_word_cmp!(
    eval_f64_scalar,
    f64,
    8,
    |s: &[u8]| f64::from_le_bytes(s.try_into().unwrap()),
    cmp_f64_op
);

fn eval_u8_cmp(deltas: &[u8], eff: &[u64], target: u8, op: MaskOp, out: &mut [u64]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512f")
    {
        // SAFETY: CPU features checked above.
        unsafe { simd_x86::eval_u8_cmp(deltas, eff, target, op, out) };
        return;
    }
    eval_u8_scalar(deltas, eff, target, op, out);
}

fn eval_u16_cmp(deltas: &[u8], eff: &[u64], target: u16, op: MaskOp, out: &mut [u64]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512f")
    {
        // SAFETY: CPU features checked above.
        unsafe { simd_x86::eval_u16_cmp(deltas, eff, target, op, out) };
        return;
    }
    eval_u16_scalar(deltas, eff, target, op, out);
}

fn eval_u32_cmp(deltas: &[u8], eff: &[u64], target: u32, op: MaskOp, out: &mut [u64]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: CPU feature checked above.
        unsafe { simd_x86::eval_u32_cmp(deltas, eff, target, op, out) };
        return;
    }
    eval_u32_scalar(deltas, eff, target, op, out);
}

fn eval_i64_w8_cmp(deltas: &[u8], base: i64, eff: &[u64], rhs: i64, op: MaskOp, out: &mut [u64]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: CPU feature checked above.
        unsafe { simd_x86::eval_i64_w8_cmp(deltas, base, eff, rhs, op, out) };
        return;
    }
    for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
        let mut bits = act;
        let mut res = 0u64;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let slot = (w << 6) | bit;
            let v = base.wrapping_add(read_delta_at(deltas, 8, slot) as i64);
            if cmp_ord(v, rhs, op) {
                res |= 1u64 << bit;
            }
        }
        *out_ref = res;
    }
}

fn eval_u64_w8_cmp(deltas: &[u8], base: u64, eff: &[u64], rhs: u64, op: MaskOp, out: &mut [u64]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: CPU feature checked above.
        unsafe { simd_x86::eval_u64_w8_cmp(deltas, base, eff, rhs, op, out) };
        return;
    }
    for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
        let mut bits = act;
        let mut res = 0u64;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let slot = (w << 6) | bit;
            let v = base.wrapping_add(read_delta_at(deltas, 8, slot));
            if cmp_ord(v, rhs, op) {
                res |= 1u64 << bit;
            }
        }
        *out_ref = res;
    }
}

fn eval_f32_cmp(payload: &[u8], eff: &[u64], rhs: f64, op: MaskOp, out: &mut [u64]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: CPU feature checked above.
        unsafe { simd_x86::eval_f32_cmp(payload, eff, rhs, op, out) };
        return;
    }
    eval_f32_scalar(payload, eff, rhs, op, out);
}

fn eval_f64_cmp(payload: &[u8], eff: &[u64], rhs: f64, op: MaskOp, out: &mut [u64]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: CPU feature checked above.
        unsafe { simd_x86::eval_f64_cmp(payload, eff, rhs, op, out) };
        return;
    }
    eval_f64_scalar(payload, eff, rhs, op, out);
}

fn eval_u8_in(deltas: &[u8], eff: &[u64], targets: &[u32], out: &mut [u64]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512f")
    {
        // SAFETY: CPU features checked above.
        unsafe { simd_x86::eval_u8_in(deltas, eff, targets, out) };
        return;
    }
    for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
        let mut bits = act;
        let mut res = 0u64;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let v = deltas[(w << 6) | bit] as u32;
            if targets.binary_search(&v).is_ok() {
                res |= 1u64 << bit;
            }
        }
        *out_ref = res;
    }
}

fn eval_u16_in(deltas: &[u8], eff: &[u64], targets: &[u32], out: &mut [u64]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512f")
    {
        // SAFETY: CPU features checked above.
        unsafe { simd_x86::eval_u16_in(deltas, eff, targets, out) };
        return;
    }
    for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
        let mut bits = act;
        let mut res = 0u64;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let off = ((w << 6) | bit) * 2;
            let v = u16::from_le_bytes(deltas[off..off + 2].try_into().unwrap()) as u32;
            if targets.binary_search(&v).is_ok() {
                res |= 1u64 << bit;
            }
        }
        *out_ref = res;
    }
}

fn eval_u32_in(deltas: &[u8], eff: &[u64], targets: &[u32], out: &mut [u64]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: CPU feature checked above.
        unsafe { simd_x86::eval_u32_in(deltas, eff, targets, out) };
        return;
    }
    for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
        let mut bits = act;
        let mut res = 0u64;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let off = ((w << 6) | bit) * 4;
            let v = u32::from_le_bytes(deltas[off..off + 4].try_into().unwrap());
            if targets.binary_search(&v).is_ok() {
                res |= 1u64 << bit;
            }
        }
        *out_ref = res;
    }
}

fn eval_i64_in_mask(
    deltas: &[u8],
    base: i64,
    width: u8,
    eff: &[u64],
    targets: &[i64],
    out: &mut [u64],
) {
    if targets.is_empty() {
        out.fill(0);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if width == 8 && std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: CPU feature checked above.
        unsafe { simd_x86::eval_i64_w8_in(deltas, base, eff, targets, out) };
        return;
    }
    for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
        let mut bits = act;
        let mut res = 0u64;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let slot = (w << 6) | bit;
            let v = base.wrapping_add(read_delta_at(deltas, width, slot) as i64);
            if targets.binary_search(&v).is_ok() {
                res |= 1u64 << bit;
            }
        }
        *out_ref = res;
    }
}

fn eval_u64_in_mask(
    deltas: &[u8],
    base: u64,
    width: u8,
    eff: &[u64],
    targets: &[u64],
    out: &mut [u64],
) {
    if targets.is_empty() {
        out.fill(0);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if width == 8 && std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: CPU feature checked above.
        unsafe { simd_x86::eval_u64_w8_in(deltas, base, eff, targets, out) };
        return;
    }
    for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
        let mut bits = act;
        let mut res = 0u64;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let slot = (w << 6) | bit;
            let v = base.wrapping_add(read_delta_at(deltas, width, slot));
            if targets.binary_search(&v).is_ok() {
                res |= 1u64 << bit;
            }
        }
        *out_ref = res;
    }
}

fn eval_f32_in_mask(payload: &[u8], eff: &[u64], targets: &[f64], out: &mut [u64]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: CPU feature checked above.
        unsafe { simd_x86::eval_f32_in(payload, eff, targets, out) };
        return;
    }
    for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
        let mut bits = act;
        let mut res = 0u64;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let off = ((w << 6) | bit) * 4;
            let v = f32::from_le_bytes(payload[off..off + 4].try_into().unwrap()) as f64;
            if targets.iter().any(|&t| cmp_f64_op(v, t, MaskOp::Eq)) {
                res |= 1u64 << bit;
            }
        }
        *out_ref = res;
    }
}

fn eval_f64_in_mask(payload: &[u8], eff: &[u64], targets: &[f64], out: &mut [u64]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: CPU feature checked above.
        unsafe { simd_x86::eval_f64_in(payload, eff, targets, out) };
        return;
    }
    for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
        let mut bits = act;
        let mut res = 0u64;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let off = ((w << 6) | bit) * 8;
            let v = f64::from_le_bytes(payload[off..off + 8].try_into().unwrap());
            if targets.iter().any(|&t| cmp_f64_op(v, t, MaskOp::Eq)) {
                res |= 1u64 << bit;
            }
        }
        *out_ref = res;
    }
}

#[cfg(target_arch = "x86_64")]
mod simd_x86 {
    use super::MaskOp;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512f")]
    unsafe fn load_zmm_chunk(bytes: &[u8], byte_off: usize, chunk_bytes: usize) -> __m512i {
        if byte_off + chunk_bytes <= bytes.len() {
            unsafe { _mm512_loadu_si512(bytes.as_ptr().add(byte_off) as *const _) }
        } else {
            let mut pad = [0u8; 64];
            let rem = bytes.len().saturating_sub(byte_off).min(chunk_bytes);
            if rem > 0 {
                pad[..rem].copy_from_slice(&bytes[byte_off..byte_off + rem]);
            }
            unsafe { _mm512_loadu_si512(pad.as_ptr() as *const _) }
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn load_ymm_f32_chunk(bytes: &[u8], byte_off: usize) -> __m512d {
        let f32s = if byte_off + 32 <= bytes.len() {
            unsafe { _mm256_loadu_ps(bytes.as_ptr().add(byte_off) as *const f32) }
        } else {
            let mut pad = [0u8; 32];
            let rem = bytes.len().saturating_sub(byte_off).min(32);
            if rem > 0 {
                pad[..rem].copy_from_slice(&bytes[byte_off..byte_off + rem]);
            }
            unsafe { _mm256_loadu_ps(pad.as_ptr() as *const f32) }
        };
        _mm512_cvtps_pd(f32s)
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn load_zmm_f64_chunk(bytes: &[u8], byte_off: usize) -> __m512d {
        if byte_off + 64 <= bytes.len() {
            unsafe { _mm512_loadu_pd(bytes.as_ptr().add(byte_off) as *const f64) }
        } else {
            let mut pad = [0u8; 64];
            let rem = bytes.len().saturating_sub(byte_off).min(64);
            if rem > 0 {
                pad[..rem].copy_from_slice(&bytes[byte_off..byte_off + rem]);
            }
            unsafe { _mm512_loadu_pd(pad.as_ptr() as *const f64) }
        }
    }

    macro_rules! dispatch_int_imm {
        ($op:expr, $target_fn:ident, $($args:expr),*) => {
            match $op {
                MaskOp::Eq => unsafe { $target_fn::<_MM_CMPINT_EQ>($($args),*) },
                MaskOp::Lt => unsafe { $target_fn::<_MM_CMPINT_LT>($($args),*) },
                MaskOp::Lte => unsafe { $target_fn::<_MM_CMPINT_LE>($($args),*) },
                MaskOp::Gt => unsafe { $target_fn::<_MM_CMPINT_NLE>($($args),*) },
                MaskOp::Gte => unsafe { $target_fn::<_MM_CMPINT_NLT>($($args),*) },
            }
        };
    }

    macro_rules! dispatch_float_imm {
        ($op:expr, $target_fn:ident, $($args:expr),*) => {
            match $op {
                MaskOp::Eq => unsafe { $target_fn::<_CMP_EQ_OQ>($($args),*) },
                MaskOp::Lt => unsafe { $target_fn::<_CMP_LT_OQ>($($args),*) },
                MaskOp::Lte => unsafe { $target_fn::<_CMP_LE_OQ>($($args),*) },
                MaskOp::Gt => unsafe { $target_fn::<_CMP_GT_OQ>($($args),*) },
                MaskOp::Gte => unsafe { $target_fn::<_CMP_GE_OQ>($($args),*) },
            }
        };
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub(super) unsafe fn eval_u8_cmp(
        deltas: &[u8],
        eff: &[u64],
        target: u8,
        op: MaskOp,
        out: &mut [u64],
    ) {
        #[target_feature(enable = "avx512f,avx512bw")]
        unsafe fn run<const IMM: i32>(
            deltas: &[u8],
            eff: &[u64],
            target: u8,
            out: &mut [u64],
        ) {
            let rhs = _mm512_set1_epi8(target as i8);
            for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
                if act == 0 {
                    *out_ref = 0;
                    continue;
                }
                let v = unsafe { load_zmm_chunk(deltas, w * 64, 64) };
                *out_ref = _mm512_cmp_epu8_mask::<IMM>(v, rhs) & act;
            }
        }
        dispatch_int_imm!(op, run, deltas, eff, target, out);
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub(super) unsafe fn eval_u16_cmp(
        deltas: &[u8],
        eff: &[u64],
        target: u16,
        op: MaskOp,
        out: &mut [u64],
    ) {
        #[target_feature(enable = "avx512f,avx512bw")]
        unsafe fn run<const IMM: i32>(
            deltas: &[u8],
            eff: &[u64],
            target: u16,
            out: &mut [u64],
        ) {
            let rhs = _mm512_set1_epi16(target as i16);
            for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
                if act == 0 {
                    *out_ref = 0;
                    continue;
                }
                let mut res = 0u64;
                for half in 0..2 {
                    let shift = half * 32;
                    let chunk_act = (act >> shift) & 0xFFFF_FFFF;
                    if chunk_act == 0 {
                        continue;
                    }
                    let v = unsafe { load_zmm_chunk(deltas, w * 128 + half * 64, 64) };
                    let m = _mm512_cmp_epu16_mask::<IMM>(v, rhs) as u64;
                    res |= (m & chunk_act) << shift;
                }
                *out_ref = res;
            }
        }
        dispatch_int_imm!(op, run, deltas, eff, target, out);
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn eval_u32_cmp(
        deltas: &[u8],
        eff: &[u64],
        target: u32,
        op: MaskOp,
        out: &mut [u64],
    ) {
        #[target_feature(enable = "avx512f")]
        unsafe fn run<const IMM: i32>(
            deltas: &[u8],
            eff: &[u64],
            target: u32,
            out: &mut [u64],
        ) {
            let rhs = _mm512_set1_epi32(target as i32);
            for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
                if act == 0 {
                    *out_ref = 0;
                    continue;
                }
                let mut res = 0u64;
                for q in 0..4 {
                    let shift = q * 16;
                    let chunk_act = (act >> shift) & 0xFFFF;
                    if chunk_act == 0 {
                        continue;
                    }
                    let v = unsafe { load_zmm_chunk(deltas, w * 256 + q * 64, 64) };
                    let m = _mm512_cmp_epu32_mask::<IMM>(v, rhs) as u64;
                    res |= (m & chunk_act) << shift;
                }
                *out_ref = res;
            }
        }
        dispatch_int_imm!(op, run, deltas, eff, target, out);
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn eval_i64_w8_cmp(
        deltas: &[u8],
        base: i64,
        eff: &[u64],
        rhs: i64,
        op: MaskOp,
        out: &mut [u64],
    ) {
        #[target_feature(enable = "avx512f")]
        unsafe fn run<const IMM: i32>(
            deltas: &[u8],
            base: i64,
            eff: &[u64],
            rhs: i64,
            out: &mut [u64],
        ) {
            let base_vec = _mm512_set1_epi64(base);
            let rhs_vec = _mm512_set1_epi64(rhs);
            for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
                if act == 0 {
                    *out_ref = 0;
                    continue;
                }
                let mut res = 0u64;
                for c in 0..8 {
                    let shift = c * 8;
                    let chunk_act = (act >> shift) & 0xFF;
                    if chunk_act == 0 {
                        continue;
                    }
                    let delta = unsafe { load_zmm_chunk(deltas, w * 512 + c * 64, 64) };
                    let vals = _mm512_add_epi64(base_vec, delta);
                    let m = _mm512_cmp_epi64_mask::<IMM>(vals, rhs_vec) as u64;
                    res |= (m & chunk_act) << shift;
                }
                *out_ref = res;
            }
        }
        dispatch_int_imm!(op, run, deltas, base, eff, rhs, out);
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn eval_u64_w8_cmp(
        deltas: &[u8],
        base: u64,
        eff: &[u64],
        rhs: u64,
        op: MaskOp,
        out: &mut [u64],
    ) {
        #[target_feature(enable = "avx512f")]
        unsafe fn run<const IMM: i32>(
            deltas: &[u8],
            base: u64,
            eff: &[u64],
            rhs: u64,
            out: &mut [u64],
        ) {
            let base_vec = _mm512_set1_epi64(base as i64);
            let rhs_vec = _mm512_set1_epi64(rhs as i64);
            for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
                if act == 0 {
                    *out_ref = 0;
                    continue;
                }
                let mut res = 0u64;
                for c in 0..8 {
                    let shift = c * 8;
                    let chunk_act = (act >> shift) & 0xFF;
                    if chunk_act == 0 {
                        continue;
                    }
                    let delta = unsafe { load_zmm_chunk(deltas, w * 512 + c * 64, 64) };
                    let vals = _mm512_add_epi64(base_vec, delta);
                    let m = _mm512_cmp_epu64_mask::<IMM>(vals, rhs_vec) as u64;
                    res |= (m & chunk_act) << shift;
                }
                *out_ref = res;
            }
        }
        dispatch_int_imm!(op, run, deltas, base, eff, rhs, out);
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn eval_f32_cmp(
        payload: &[u8],
        eff: &[u64],
        rhs: f64,
        op: MaskOp,
        out: &mut [u64],
    ) {
        #[target_feature(enable = "avx512f")]
        unsafe fn run<const IMM: i32>(
            payload: &[u8],
            eff: &[u64],
            rhs: f64,
            out: &mut [u64],
        ) {
            let rhs_vec = _mm512_set1_pd(rhs);
            for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
                if act == 0 {
                    *out_ref = 0;
                    continue;
                }
                let mut res = 0u64;
                for c in 0..8 {
                    let shift = c * 8;
                    let chunk_act = (act >> shift) & 0xFF;
                    if chunk_act == 0 {
                        continue;
                    }
                    let vals = unsafe { load_ymm_f32_chunk(payload, w * 256 + c * 32) };
                    let m = _mm512_cmp_pd_mask::<IMM>(vals, rhs_vec) as u64;
                    res |= (m & chunk_act) << shift;
                }
                *out_ref = res;
            }
        }
        dispatch_float_imm!(op, run, payload, eff, rhs, out);
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn eval_f64_cmp(
        payload: &[u8],
        eff: &[u64],
        rhs: f64,
        op: MaskOp,
        out: &mut [u64],
    ) {
        #[target_feature(enable = "avx512f")]
        unsafe fn run<const IMM: i32>(
            payload: &[u8],
            eff: &[u64],
            rhs: f64,
            out: &mut [u64],
        ) {
            let rhs_vec = _mm512_set1_pd(rhs);
            for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
                if act == 0 {
                    *out_ref = 0;
                    continue;
                }
                let mut res = 0u64;
                for c in 0..8 {
                    let shift = c * 8;
                    let chunk_act = (act >> shift) & 0xFF;
                    if chunk_act == 0 {
                        continue;
                    }
                    let vals = unsafe { load_zmm_f64_chunk(payload, w * 512 + c * 64) };
                    let m = _mm512_cmp_pd_mask::<IMM>(vals, rhs_vec) as u64;
                    res |= (m & chunk_act) << shift;
                }
                *out_ref = res;
            }
        }
        dispatch_float_imm!(op, run, payload, eff, rhs, out);
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub(super) unsafe fn eval_u8_in(
        deltas: &[u8],
        eff: &[u64],
        targets: &[u32],
        out: &mut [u64],
    ) {
        for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
            if act == 0 {
                *out_ref = 0;
                continue;
            }
            let v = unsafe { load_zmm_chunk(deltas, w * 64, 64) };
            let mut m = 0u64;
            for &t in targets {
                m |= _mm512_cmp_epu8_mask::<_MM_CMPINT_EQ>(v, _mm512_set1_epi8(t as i8));
            }
            *out_ref = m & act;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub(super) unsafe fn eval_u16_in(
        deltas: &[u8],
        eff: &[u64],
        targets: &[u32],
        out: &mut [u64],
    ) {
        for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
            if act == 0 {
                *out_ref = 0;
                continue;
            }
            let mut res = 0u64;
            for half in 0..2 {
                let shift = half * 32;
                let chunk_act = (act >> shift) & 0xFFFF_FFFF;
                if chunk_act == 0 {
                    continue;
                }
                let v = unsafe { load_zmm_chunk(deltas, w * 128 + half * 64, 64) };
                let mut m = 0u64;
                for &t in targets {
                    m |= _mm512_cmp_epu16_mask::<_MM_CMPINT_EQ>(v, _mm512_set1_epi16(t as i16))
                        as u64;
                }
                res |= (m & chunk_act) << shift;
            }
            *out_ref = res;
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn eval_u32_in(
        deltas: &[u8],
        eff: &[u64],
        targets: &[u32],
        out: &mut [u64],
    ) {
        for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
            if act == 0 {
                *out_ref = 0;
                continue;
            }
            let mut res = 0u64;
            for q in 0..4 {
                let shift = q * 16;
                let chunk_act = (act >> shift) & 0xFFFF;
                if chunk_act == 0 {
                    continue;
                }
                let v = unsafe { load_zmm_chunk(deltas, w * 256 + q * 64, 64) };
                let mut m = 0u64;
                for &t in targets {
                    m |= _mm512_cmp_epu32_mask::<_MM_CMPINT_EQ>(v, _mm512_set1_epi32(t as i32))
                        as u64;
                }
                res |= (m & chunk_act) << shift;
            }
            *out_ref = res;
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn eval_i64_w8_in(
        deltas: &[u8],
        base: i64,
        eff: &[u64],
        targets: &[i64],
        out: &mut [u64],
    ) {
        let base_vec = _mm512_set1_epi64(base);
        for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
            if act == 0 {
                *out_ref = 0;
                continue;
            }
            let mut res = 0u64;
            for c in 0..8 {
                let shift = c * 8;
                let chunk_act = (act >> shift) & 0xFF;
                if chunk_act == 0 {
                    continue;
                }
                let delta = unsafe { load_zmm_chunk(deltas, w * 512 + c * 64, 64) };
                let vals = _mm512_add_epi64(base_vec, delta);
                let mut m = 0u64;
                for &t in targets {
                    m |= _mm512_cmp_epi64_mask::<_MM_CMPINT_EQ>(vals, _mm512_set1_epi64(t))
                        as u64;
                }
                res |= (m & chunk_act) << shift;
            }
            *out_ref = res;
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn eval_u64_w8_in(
        deltas: &[u8],
        base: u64,
        eff: &[u64],
        targets: &[u64],
        out: &mut [u64],
    ) {
        let base_vec = _mm512_set1_epi64(base as i64);
        for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
            if act == 0 {
                *out_ref = 0;
                continue;
            }
            let mut res = 0u64;
            for c in 0..8 {
                let shift = c * 8;
                let chunk_act = (act >> shift) & 0xFF;
                if chunk_act == 0 {
                    continue;
                }
                let delta = unsafe { load_zmm_chunk(deltas, w * 512 + c * 64, 64) };
                let vals = _mm512_add_epi64(base_vec, delta);
                let mut m = 0u64;
                for &t in targets {
                    m |= _mm512_cmp_epu64_mask::<_MM_CMPINT_EQ>(
                        vals,
                        _mm512_set1_epi64(t as i64),
                    ) as u64;
                }
                res |= (m & chunk_act) << shift;
            }
            *out_ref = res;
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn eval_f32_in(
        payload: &[u8],
        eff: &[u64],
        targets: &[f64],
        out: &mut [u64],
    ) {
        for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
            if act == 0 {
                *out_ref = 0;
                continue;
            }
            let mut res = 0u64;
            for c in 0..8 {
                let shift = c * 8;
                let chunk_act = (act >> shift) & 0xFF;
                if chunk_act == 0 {
                    continue;
                }
                let vals = unsafe { load_ymm_f32_chunk(payload, w * 256 + c * 32) };
                let mut m = 0u64;
                for &t in targets {
                    m |= _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(vals, _mm512_set1_pd(t)) as u64;
                }
                res |= (m & chunk_act) << shift;
            }
            *out_ref = res;
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn eval_f64_in(
        payload: &[u8],
        eff: &[u64],
        targets: &[f64],
        out: &mut [u64],
    ) {
        for (w, (&act, out_ref)) in eff.iter().zip(out.iter_mut()).enumerate() {
            if act == 0 {
                *out_ref = 0;
                continue;
            }
            let mut res = 0u64;
            for c in 0..8 {
                let shift = c * 8;
                let chunk_act = (act >> shift) & 0xFF;
                if chunk_act == 0 {
                    continue;
                }
                let vals = unsafe { load_zmm_f64_chunk(payload, w * 512 + c * 64) };
                let mut m = 0u64;
                for &t in targets {
                    m |= _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(vals, _mm512_set1_pd(t)) as u64;
                }
                res |= (m & chunk_act) << shift;
            }
            *out_ref = res;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use izzydb_core::schema::{AttributeConfig, AttributeValue, CollectionConfig};
    use izzydb_storage::leaf_attrs::LeafAttrBlockBuilder;

    fn test_schema() -> (CollectionSchema, Vec<LeafAttrSpec>) {
        let mut cfg = CollectionConfig::without_vectors();
        cfg.attributes = vec![
            AttributeConfig::new("flag", AttributeType::Bool),
            AttributeConfig::new("i_const", AttributeType::Int),
            AttributeConfig::new("i_u8", AttributeType::Int),
            AttributeConfig::new("u_u16", AttributeType::Uint),
            AttributeConfig::new("u_u32", AttributeType::Uint),
            AttributeConfig::new("i_w8", AttributeType::Int),
            AttributeConfig::new("f_narrow", AttributeType::Float),
            AttributeConfig::new("f_wide", AttributeType::Float),
        ];
        let schema = CollectionSchema::from_config(&cfg).unwrap();
        let specs = schema
            .entries()
            .iter()
            .map(|e| LeafAttrSpec {
                attr_id: e.id,
                attr_type: e.attr_type,
            })
            .collect();
        (schema, specs)
    }

    fn reference_and_mask(filter: &Filter, schema: &CollectionSchema, specs: &[LeafAttrSpec], view: &LeafAttrView<'_>, mask: &mut [u64]) -> bool {
        let leaf_filter = LeafAttrFilter::new(schema, specs.to_vec(), filter).unwrap();
        let slot_cap = view.slot_cap();
        let mut any = false;
        for (w_idx, word_ref) in mask.iter_mut().enumerate() {
            let mut bits = *word_ref;
            let mut out = 0u64;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let slot = (w_idx << 6) | bit;
                if slot < slot_cap && leaf_filter.eval(view, slot) {
                    out |= 1u64 << bit;
                    any = true;
                }
            }
            *word_ref = out;
        }
        any
    }

    #[test]
    fn test_leaf_predicate_simd_matches_scalar() {
        let (schema, specs) = test_schema();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for slot_cap in [0usize, 1, 7, 63, 64, 65, 130, 1100] {
            let mut builder = LeafAttrBlockBuilder::new(&specs, slot_cap);
            for slot in 0..slot_cap {
                if slot % 7 != 0 {
                    builder.set(slot, 0, &AttributeValue::Bool((slot & 1) == 0));
                }
                if slot % 5 != 0 {
                    builder.set(slot, 1, &AttributeValue::Int(-42));
                }
                if slot % 6 != 0 {
                    builder.set(slot, 2, &AttributeValue::Int(-100 + (slot % 200) as i64));
                }
                if slot % 8 != 0 {
                    builder.set(slot, 3, &AttributeValue::Uint((slot * 37 % 50_000) as u64));
                }
                if slot % 9 != 0 {
                    builder.set(slot, 4, &AttributeValue::Uint(1_000_000 + (slot as u64 * 123_456)));
                }
                if slot % 11 != 0 {
                    let v = match slot % 4 {
                        0 => i64::MIN + (slot as i64),
                        1 => i64::MAX - (slot as i64),
                        _ => (slot as i64).wrapping_mul(1_000_000_007),
                    };
                    builder.set(slot, 5, &AttributeValue::Int(v));
                }
                if slot % 10 != 0 {
                    let f = if slot == 3 {
                        -0.0
                    } else if slot == 5 {
                        f64::NAN
                    } else {
                        ((slot % 50) as f32 * 0.5) as f64
                    };
                    builder.set(slot, 6, &AttributeValue::Float(f));
                }
                if slot % 12 != 0 {
                    let f = if slot == 4 {
                        f64::NEG_INFINITY
                    } else if slot == 6 {
                        f64::NAN
                    } else {
                        (slot as f64) * 1.125 + 0.1234567890123
                    };
                    builder.set(slot, 7, &AttributeValue::Float(f));
                }
            }
            let encoded = builder.finish().encode();
            let view = LeafAttrView::parse(&encoded).unwrap();
            let empty_view = LeafAttrView::empty(slot_cap);

            let filters = vec![
                Filter::Eq("flag".into(), ScalarValue::Bool(true)),
                Filter::NotEq("flag".into(), ScalarValue::Bool(false)),
                Filter::IsNull("flag".into()),
                Filter::IsNotNull("flag".into()),
                Filter::Eq("i_const".into(), ScalarValue::Int(-42)),
                Filter::Lt("i_const".into(), ScalarValue::Int(-41)),
                Filter::Gt("i_const".into(), ScalarValue::Int(-42)),
                Filter::Lt("i_u8".into(), ScalarValue::Int(10)),
                Filter::Lte("i_u8".into(), ScalarValue::Int(-101)),
                Filter::Gt("i_u8".into(), ScalarValue::Int(200)),
                Filter::Eq("i_u8".into(), ScalarValue::Int(0)),
                Filter::NotEq("i_u8".into(), ScalarValue::Int(5)),
                Filter::In(
                    "i_u8".into(),
                    vec![ScalarValue::Int(-50), ScalarValue::Int(0), ScalarValue::Int(999)],
                ),
                Filter::NotIn(
                    "i_u8".into(),
                    vec![ScalarValue::Int(-50), ScalarValue::Null],
                ),
                Filter::Gte("u_u16".into(), ScalarValue::Uint(25_000)),
                Filter::In(
                    "u_u16".into(),
                    vec![ScalarValue::Uint(0), ScalarValue::Uint(370), ScalarValue::Uint(99_999)],
                ),
                Filter::Lt("u_u32".into(), ScalarValue::Uint(15_000_000)),
                Filter::Eq("i_w8".into(), ScalarValue::Int(i64::MIN)),
                Filter::Gt("i_w8".into(), ScalarValue::Int(0)),
                Filter::Lte("i_w8".into(), ScalarValue::Int(i64::MAX - 1)),
                Filter::In(
                    "i_w8".into(),
                    vec![ScalarValue::Int(i64::MIN), ScalarValue::Int(i64::MAX)],
                ),
                Filter::Lt("f_narrow".into(), ScalarValue::Float(10.3)),
                Filter::Eq("f_narrow".into(), ScalarValue::Float(0.0)),
                Filter::NotEq("f_narrow".into(), ScalarValue::Float(0.0)),
                Filter::In(
                    "f_narrow".into(),
                    vec![ScalarValue::Float(0.0), ScalarValue::Float(5.5)],
                ),
                Filter::Gte("f_wide".into(), ScalarValue::Float(25.0)),
                Filter::Lt("f_wide".into(), ScalarValue::Float(0.0)),
                Filter::And(vec![
                    Filter::Eq("flag".into(), ScalarValue::Bool(true)),
                    Filter::Lt("i_u8".into(), ScalarValue::Int(25)),
                    Filter::Not(Box::new(Filter::Eq("u_u16".into(), ScalarValue::Uint(0)))),
                ]),
                Filter::Or(vec![
                    Filter::IsNull("f_narrow".into()),
                    Filter::Gt("f_wide".into(), ScalarValue::Float(50.0)),
                    Filter::Eq("i_const".into(), ScalarValue::Int(-42)),
                ]),
            ];

            let words = slot_cap.div_ceil(64).max(1);
            let mut initial_mask = vec![0u64; words];
            for w in &mut initial_mask {
                *w = next_u64() | 0x5555_5555_5555_5555u64;
            }
            if slot_cap == 0 {
                initial_mask[0] = u64::MAX;
            }

            for filter in &filters {
                let leaf_filter = LeafAttrFilter::new(&schema, specs.clone(), filter).unwrap();
                for target_view in [&view, &empty_view] {
                    let mut simd_mask = initial_mask.clone();
                    let mut ref_mask = initial_mask.clone();
                    let simd_any = leaf_filter.and_mask(target_view, &mut simd_mask);
                    let ref_any =
                        reference_and_mask(filter, &schema, &specs, target_view, &mut ref_mask);
                    assert_eq!(
                        simd_any, ref_any,
                        "any mismatch for filter {filter:?}, slot_cap={slot_cap}"
                    );
                    assert_eq!(
                        simd_mask, ref_mask,
                        "mask mismatch for filter {filter:?}, slot_cap={slot_cap}"
                    );
                }
            }
        }
    }
}
