//! Attribute-ordered top-k queries (`ORDER BY`) over v3 `cf_attr_postings`
//! and [`AttrReader`].
//!
//! * Broad / unfiltered queries stream `cf_attr_postings` in `(value, seg)` key order
//!   (forward for `Asc`, reverse for `Desc`), merge segments per value into a [`RowSet`],
//!   AND with segment liveness + filter, and stop after `top_k` rows at the end of a value group.
//! * Selective filters (materialized `<= 8,192` rows) read sort keys via [`AttrReader`]
//!   and sort in memory.
//! * Documents whose primary key is absent / `Null` are placed first or last per [`NullsOrder`].
//!
//! Ties are broken by the next `order_by` key, then by ascending `DocId`.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::sync::Arc;

use roaring::RoaringBitmap;

use izzydb_core::config::{AttrId, DocId, RowId, SegmentId};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::facet::{FacetSpec, FacetedSearchResponse};
use izzydb_core::filter::Filter;
use izzydb_core::rank::{NullsOrder, OrderBySpec, OrderedResult, SortDirection, validate_order_by};
use izzydb_core::rowset::{Liveness, RowSet};
use izzydb_core::schema::{ColumnStorage, ScalarValue};
use izzydb_storage::SegmentTableSnapshot;
use izzydb_storage::codec::{
    SegPostingView, decode_scalar_val_bytes, ordered_type_tag,
};

use crate::attr_reader::{AttrReader, ColumnReader};
use crate::collection::Collection;
use crate::facet::Population;
use crate::filter_plan::{
    Resolved, RowOutcome, materialize, materialize_residual, produce, resolve_adaptive,
};
use crate::planner::{
    CostParams, ExecStats, FilterQuery, OrderPlan, PlanContext, PlanNode, ResidualPlan,
    materialize_filter, plan_order,
};
use crate::segments::RowResolver;

fn scalar_cmp(a: &ScalarValue, b: &ScalarValue) -> Ordering {
    match (a, b) {
        (ScalarValue::Int(x), ScalarValue::Int(y)) => x.cmp(y),
        (ScalarValue::Uint(x), ScalarValue::Uint(y)) => x.cmp(y),
        (ScalarValue::Float(x), ScalarValue::Float(y)) => x.partial_cmp(y).unwrap_or(Ordering::Equal),
        (ScalarValue::String(x), ScalarValue::String(y)) => x.as_bytes().cmp(y.as_bytes()),
        (ScalarValue::Bool(x), ScalarValue::Bool(y)) => x.cmp(y),
        _ => Ordering::Equal,
    }
}

/// Compare two key tuples under `specs` (nulls placed per spec regardless of direction).
fn cmp_keys(specs: &[OrderBySpec], a: &[ScalarValue], b: &[ScalarValue]) -> Ordering {
    for (spec, (x, y)) in specs.iter().zip(a.iter().zip(b)) {
        let ord = match (matches!(x, ScalarValue::Null), matches!(y, ScalarValue::Null)) {
            (true, true) => Ordering::Equal,
            (true, false) => match spec.nulls {
                NullsOrder::First => Ordering::Less,
                NullsOrder::Last => Ordering::Greater,
            },
            (false, true) => match spec.nulls {
                NullsOrder::First => Ordering::Greater,
                NullsOrder::Last => Ordering::Less,
            },
            (false, false) => {
                let o = scalar_cmp(x, y);
                match spec.direction {
                    SortDirection::Asc => o,
                    SortDirection::Desc => o.reverse(),
                }
            }
        };
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

/// The rows an ordered stream may emit, borrowed from the executed filter.
///
/// ```text
/// OrderPopulation::Lazy { seed: Some(&tenant_rows), residual: &price_below_90 }
/// ```
#[derive(Debug, Clone, Copy)]
pub(crate) enum OrderPopulation<'o> {
    /// Every live row.
    AllLive,
    /// Exactly these rows.
    RowSet(&'o RowSet),
    /// Rows of the seed that pass the residual, checked one value group at a time.
    Lazy {
        /// Candidate rows; every live row when `None`.
        seed: Option<&'o RowSet>,
        /// The predicate left to check.
        residual: &'o ResidualPlan,
    },
}

impl<'o> OrderPopulation<'o> {
    /// The population of an executed filter, or `None` when it matched nothing.
    pub(crate) fn of(outcome: &'o RowOutcome) -> Option<Self> {
        Some(match outcome {
            RowOutcome::Empty => return None,
            RowOutcome::All => Self::AllLive,
            RowOutcome::Rows(rows) => Self::RowSet(rows),
            RowOutcome::Lazy { residual, seed, .. } => Self::Lazy {
                seed: seed.as_ref(),
                residual,
            },
        })
    }
}

impl Collection {
    /// Top-`top_k` documents ordered by one or more attributes, optionally restricted by `filter`.
    ///
    /// The primary key must be a `filterable` ordered scalar (`Int` / `Uint` / `Float` / `String`);
    /// secondary keys only need to be ordered scalars. Equal key tuples tie-break by ascending `DocId`.
    pub fn query_ordered(
        &self,
        order_by: &[OrderBySpec],
        filter: Option<&Filter>,
        top_k: usize,
    ) -> Result<Vec<OrderedResult>> {
        validate_order_by(&self.schema, order_by)?;
        let ctx = self.plan_context()?;
        let query = filter
            .map(|f| FilterQuery::new(&ctx, CostParams::DEFAULT, f))
            .transpose()?;
        self.query_ordered_in(
            &ctx,
            order_by,
            query.as_ref(),
            top_k,
            &mut ExecStats::default(),
        )
    }

    /// Plan an `ORDER BY` against `ctx` and run the plan. `order_by` must be validated.
    pub(crate) fn query_ordered_in(
        &self,
        ctx: &PlanContext<'_>,
        order_by: &[OrderBySpec],
        filter: Option<&FilterQuery>,
        top_k: usize,
        stats: &mut ExecStats,
    ) -> Result<Vec<OrderedResult>> {
        if top_k == 0 || self.is_empty() {
            return Ok(Vec::new());
        }
        let plan = plan_order(ctx, &CostParams::DEFAULT, filter)?;
        let Resolved { node, input } = resolve_adaptive(ctx, &plan, filter, stats, |_| true)?;
        let order = match node {
            PlanNode::Empty => return Ok(Vec::new()),
            PlanNode::OrderBy(order) => order,
            other => {
                return Err(TreeError::InvariantViolation(format!(
                    "ORDER BY cannot run plan {other:?}"
                )));
            }
        };
        match order {
            OrderPlan::InMemorySort { population } => {
                let outcome = produce(ctx, population, input, filter, stats)?;
                let rows: Vec<RowId> = materialize(ctx, &outcome)?.iter().collect();
                Ok(to_results(self.sort_rows(ctx, order_by, &rows, top_k)?))
            }
            OrderPlan::StreamPostings { population } => {
                let outcome = produce(ctx, population, input, filter, stats)?;
                let Some(population) = OrderPopulation::of(&outcome) else {
                    return Ok(Vec::new());
                };
                self.stream_ordered(ctx, order_by, filter, population, top_k)
            }
        }
    }

    /// The first `top_k` rows of `population` in key order, from attribute postings.
    fn stream_ordered(
        &self,
        ctx: &PlanContext<'_>,
        order_by: &[OrderBySpec],
        filter: Option<&FilterQuery>,
        population: OrderPopulation<'_>,
        top_k: usize,
    ) -> Result<Vec<OrderedResult>> {
        let filter = filter.map(FilterQuery::filter);
        let primary = &order_by[0];
        let mut results: Vec<(DocId, Vec<ScalarValue>)> = Vec::new();

        if primary.nulls == NullsOrder::First {
            let null_rows = null_primary_rows(ctx, primary, filter)?;
            results.extend(self.sort_rows(ctx, order_by, &null_rows, top_k)?);
        }

        if results.len() < top_k {
            let reader = ColumnReader::new(ctx);
            self.stream_value_groups(ctx, primary, population, &mut |value, group_rows| {
                let remaining = top_k - results.len();
                if order_by.len() == 1 {
                    let doc_ids = RowResolver::resolve_all(&self.storage, &group_rows)?;
                    let mut pairs: Vec<(DocId, Vec<ScalarValue>)> = doc_ids
                        .into_iter()
                        .map(|id| (id, vec![value.clone()]))
                        .collect();
                    if pairs.len() > remaining {
                        pairs.select_nth_unstable_by(remaining - 1, |a, b| a.0.cmp(&b.0));
                        pairs.truncate(remaining);
                    }
                    pairs.sort_unstable_by_key(|a| a.0);
                    results.extend(pairs);
                } else {
                    let sorted = sort_rows_with_reader(
                        &self.storage,
                        &self.schema,
                        &reader,
                        order_by,
                        &group_rows,
                        remaining,
                    )?;
                    results.extend(sorted);
                }
                Ok(results.len() < top_k)
            })?;
        }

        if results.len() < top_k && primary.nulls == NullsOrder::Last {
            let null_rows = null_primary_rows(ctx, primary, filter)?;
            results.extend(self.sort_rows(ctx, order_by, &null_rows, top_k - results.len())?);
        }
        results.truncate(top_k);
        Ok(to_results(results))
    }

    /// [`Collection::query_ordered`] plus facets over every document matching `filter`.
    pub fn query_ordered_with_facets(
        &self,
        order_by: &[OrderBySpec],
        filter: Option<&Filter>,
        top_k: usize,
        facets: &[FacetSpec],
    ) -> Result<FacetedSearchResponse<OrderedResult>> {
        validate_order_by(&self.schema, order_by)?;
        let ctx = self.plan_context()?;
        let query = filter
            .map(|f| FilterQuery::new(&ctx, CostParams::DEFAULT, f))
            .transpose()?;
        let mut stats = ExecStats::default();
        let hits = self.query_ordered_in(&ctx, order_by, query.as_ref(), top_k, &mut stats)?;
        let (facets, total_hits) = crate::facet::compute_facets(
            &ctx,
            facets,
            Population::Query {
                filter,
                rank_bm: None,
            },
            &mut stats,
        )?;
        Ok(FacetedSearchResponse {
            hits,
            facets,
            total_hits,
        })
    }

    fn sort_rows(
        &self,
        ctx: &PlanContext<'_>,
        order_by: &[OrderBySpec],
        rows: &[RowId],
        limit: usize,
    ) -> Result<Vec<(DocId, Vec<ScalarValue>)>> {
        let reader = ColumnReader::new(ctx);
        sort_rows_with_reader(&self.storage, &self.schema, &reader, order_by, rows, limit)
    }

    /// Stream `(value, sorted RowIds)` groups of documents matching `pop` in the order of `spec`
    /// by walking `cf_attr_postings` (`reverse` for `Desc`). `f` returns `false` to stop.
    pub(crate) fn stream_value_groups(
        &self,
        ctx: &PlanContext<'_>,
        spec: &OrderBySpec,
        pop: OrderPopulation<'_>,
        f: &mut dyn FnMut(ScalarValue, Vec<RowId>) -> Result<bool>,
    ) -> Result<()> {
        let entry = self.schema.get_by_name(&spec.attr).ok_or_else(|| {
            TreeError::InvalidQuery(format!("unknown attribute '{}'", spec.attr))
        })?;
        let tag = ordered_type_tag(entry.attr_type)?;
        let reverse = spec.direction == SortDirection::Desc;
        let snap = Arc::clone(&ctx.snap);

        let mut cur_val: Option<Vec<u8>> = None;
        let mut cur_segs: BTreeMap<SegmentId, RoaringBitmap> = BTreeMap::new();
        let mut stopped = false;

        let mut flush_group = |val_bytes: &[u8],
                           segs: BTreeMap<SegmentId, RoaringBitmap>,
                           snap: &SegmentTableSnapshot|
         -> Result<bool> {
            let mut rs = RowSet::from_sorted_segs(segs.into_iter().collect()).and_live(snap);
            match pop {
                OrderPopulation::AllLive => {}
                OrderPopulation::RowSet(mask) => {
                    rs = rs.and(mask);
                }
                OrderPopulation::Lazy { seed, residual } => {
                    if let Some(s) = seed {
                        rs = rs.and(s);
                    }
                    if !rs.is_empty() {
                        rs = materialize_residual(ctx, residual, Some(&rs))?;
                    }
                }
            }
            if rs.is_empty() {
                return Ok(true);
            }
            let group_rows: Vec<RowId> = rs.iter().collect();
            let value = decode_scalar_val_bytes(tag, val_bytes)?;
            f(value, group_rows)
        };

        if entry.storage == ColumnStorage::Detached {
            let col_gen = ctx.detached_gen(entry.id);
            let (ow_live_by_seg, mut ow_true_vals) =
                crate::detached::collect_overwritten_true_values(
                    &self.storage,
                    &snap,
                    entry,
                    col_gen,
                )?;

            let pop_allows_seg = |seg: SegmentId| -> bool {
                if !snap.is_visible_segment(seg) {
                    return false;
                }
                match pop {
                    OrderPopulation::RowSet(mask) => mask.segment(seg).is_some(),
                    OrderPopulation::Lazy { seed: Some(s), .. } => s.segment(seg).is_some(),
                    _ => true,
                }
            };

            type FlushGroupFn<'a> =
                &'a mut dyn FnMut(&[u8], BTreeMap<SegmentId, RoaringBitmap>, &SegmentTableSnapshot) -> Result<bool>;
            let flush_ow_before = |target_val: Option<&[u8]>,
                                   ow_true_vals: &mut BTreeMap<Vec<u8>, BTreeMap<SegmentId, RoaringBitmap>>,
                                   flush_group: FlushGroupFn<'_>|
             -> Result<bool> {
                loop {
                    let next_key = if reverse {
                        ow_true_vals.keys().next_back().cloned()
                    } else {
                        ow_true_vals.keys().next().cloned()
                    };
                    let Some(k) = next_key else {
                        return Ok(true);
                    };
                    let comes_before = match target_val {
                        None => true,
                        Some(tv) => {
                            if reverse {
                                k.as_slice() > tv
                            } else {
                                k.as_slice() < tv
                            }
                        }
                    };
                    if !comes_before {
                        return Ok(true);
                    }
                    let segs = ow_true_vals.remove(&k).unwrap();
                    if !flush_group(&k, segs, &snap)? {
                        return Ok(false);
                    }
                }
            };

            self.storage.visit_detached_postings_prefix(
                entry.id,
                col_gen,
                tag,
                reverse,
                |val_bytes, seg, posting| {
                    if !pop_allows_seg(seg) {
                        return Ok(true);
                    }
                    if cur_val.as_deref() != Some(val_bytes) {
                        if let Some(prev_val) = cur_val.take() {
                            if !flush_ow_before(Some(&prev_val), &mut ow_true_vals, &mut flush_group)? {
                                stopped = true;
                                return Ok(false);
                            }
                            let mut prev_segs = std::mem::take(&mut cur_segs);
                            if let Some(extra) = ow_true_vals.remove(&prev_val) {
                                for (eseg, ebm) in extra {
                                    if pop_allows_seg(eseg) {
                                        *prev_segs.entry(eseg).or_default() |= ebm;
                                    }
                                }
                            }
                            if !flush_group(&prev_val, prev_segs, &snap)? {
                                stopped = true;
                                return Ok(false);
                            }
                        }
                        if !flush_ow_before(Some(val_bytes), &mut ow_true_vals, &mut flush_group)? {
                            stopped = true;
                            return Ok(false);
                        }
                        cur_val = Some(val_bytes.to_vec());
                    }
                    let dst = cur_segs.entry(seg).or_default();
                    SegPostingView::parse(posting)?.or_into(dst)?;
                    if let Some(ow_bm) = ow_live_by_seg.get(&seg) {
                        *dst -= ow_bm;
                    }
                    Ok(true)
                },
            )?;

            if !stopped && let Some(last_val) = cur_val.take() {
                if flush_ow_before(Some(&last_val), &mut ow_true_vals, &mut flush_group)? {
                    let mut last_segs = std::mem::take(&mut cur_segs);
                    if let Some(extra) = ow_true_vals.remove(&last_val) {
                        for (eseg, ebm) in extra {
                            if pop_allows_seg(eseg) {
                                *last_segs.entry(eseg).or_default() |= ebm;
                            }
                        }
                    }
                    if !flush_group(&last_val, last_segs, &snap)? {
                        stopped = true;
                    }
                } else {
                    stopped = true;
                }
            }
            if !stopped {
                let _ = flush_ow_before(None, &mut ow_true_vals, &mut flush_group)?;
            }
        } else {
            self.storage
                .visit_attr_postings_prefix(entry.id, tag, reverse, |val_bytes, seg, posting| {
                    if !snap.is_visible_segment(seg) {
                        return Ok(true);
                    }
                    let allowed_seg = match pop {
                        OrderPopulation::RowSet(mask) => mask.segment(seg).is_some(),
                        OrderPopulation::Lazy { seed: Some(s), .. } => s.segment(seg).is_some(),
                        _ => true,
                    };
                    if !allowed_seg {
                        return Ok(true);
                    }

                    if cur_val.as_deref() != Some(val_bytes) {
                        if let Some(prev_val) = cur_val.take() {
                            let keep_going =
                                flush_group(&prev_val, std::mem::take(&mut cur_segs), &snap)?;
                            if !keep_going {
                                stopped = true;
                                return Ok(false);
                            }
                        }
                        cur_val = Some(val_bytes.to_vec());
                    }

                    let dst = cur_segs.entry(seg).or_default();
                    SegPostingView::parse(posting)?.or_into(dst)?;
                    Ok(true)
                })?;

            if !stopped && let Some(last_val) = cur_val.take() {
                let _ = flush_group(&last_val, std::mem::take(&mut cur_segs), &snap)?;
            }
        }
        Ok(())
    }
}

/// Rows matching `filter` that have no value for the primary sort key.
fn null_primary_rows(
    ctx: &PlanContext<'_>,
    primary: &OrderBySpec,
    filter: Option<&Filter>,
) -> Result<Vec<RowId>> {
    let is_null = Filter::IsNull(primary.attr.clone());
    let combined = match filter {
        Some(f) => Filter::And(vec![is_null, f.clone()]),
        None => is_null,
    };
    Ok(materialize_filter(ctx, &combined)?.iter().collect())
}

fn sort_rows_with_reader(
    storage: &izzydb_storage::Storage,
    schema: &izzydb_core::schema::CollectionSchema,
    reader: &dyn AttrReader,
    order_by: &[OrderBySpec],
    rows: &[RowId],
    limit: usize,
) -> Result<Vec<(DocId, Vec<ScalarValue>)>> {
    if limit == 0 || rows.is_empty() {
        return Ok(Vec::new());
    }
    let mut sorted_rows = rows.to_vec();
    sorted_rows.sort_unstable();
    sorted_rows.dedup();

    let doc_ids = RowResolver::resolve_all(storage, &sorted_rows)?;
    let attr_ids: Vec<AttrId> = order_by
        .iter()
        .map(|s| schema.get_by_name(&s.attr).map(|e| e.id).unwrap_or_default())
        .collect();

    let mut per_attr_vals: Vec<Vec<Option<ScalarValue>>> =
        vec![Vec::with_capacity(sorted_rows.len()); attr_ids.len()];
    for (col_buf, &attr_id) in per_attr_vals.iter_mut().zip(&attr_ids) {
        reader.read_scalars(attr_id, &sorted_rows, col_buf)?;
    }

    let mut items: Vec<(DocId, Vec<ScalarValue>)> = Vec::with_capacity(sorted_rows.len());
    for (idx, doc_id) in doc_ids.into_iter().enumerate() {
        let keys = per_attr_vals
            .iter()
            .map(|col| col[idx].clone().unwrap_or(ScalarValue::Null))
            .collect();
        items.push((doc_id, keys));
    }

    let cmp = |a: &(DocId, Vec<ScalarValue>), b: &(DocId, Vec<ScalarValue>)| {
        cmp_keys(order_by, &a.1, &b.1).then_with(|| a.0.cmp(&b.0))
    };
    if items.len() > limit {
        items.select_nth_unstable_by(limit - 1, cmp);
        items.truncate(limit);
    }
    items.sort_by(cmp);
    Ok(items)
}

fn to_results(rows: Vec<(DocId, Vec<ScalarValue>)>) -> Vec<OrderedResult> {
    rows.into_iter()
        .map(|(id, sort_values)| OrderedResult { id, sort_values })
        .collect()
}
