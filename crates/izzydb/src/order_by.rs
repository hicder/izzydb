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
use izzydb_core::schema::{CollectionSchema, ScalarValue};
use izzydb_storage::SegmentTableSnapshot;
use izzydb_storage::codec::{
    SegPostingView, decode_scalar_val_bytes, ordered_type_tag,
};
use izzydb_storage::column::ColumnDict;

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
        let mut results: Vec<SortedRow> = Vec::new();
        self.walk_ordered(ctx, order_by, filter, stats, &mut |batch| {
            let remaining = top_k - results.len();
            results.extend(self.sort_batch(ctx, order_by, &batch, remaining)?);
            Ok(results.len() < top_k)
        })?;
        results.truncate(top_k);
        Ok(results.into_iter().map(SortedRow::into_result).collect())
    }

    /// Plan an `ORDER BY` against `ctx` and hand its rows to `f` in batches, in key order.
    ///
    /// Batches follow the primary key: documents with no primary value first or last per
    /// [`NullsOrder`], and every other batch holds the matching documents of one primary value.
    /// Rows inside a batch are unsorted; [`Collection::sort_batch`] orders them. `f` returns
    /// `false` to stop. `order_by` must be validated.
    pub(crate) fn walk_ordered(
        &self,
        ctx: &PlanContext<'_>,
        order_by: &[OrderBySpec],
        filter: Option<&FilterQuery>,
        stats: &mut ExecStats,
        f: &mut dyn FnMut(OrderBatch) -> Result<bool>,
    ) -> Result<()> {
        let plan = plan_order(ctx, &CostParams::DEFAULT, filter)?;
        let Resolved { node, input } = resolve_adaptive(ctx, &plan, filter, stats, |_| true)?;
        let order = match node {
            PlanNode::Empty => return Ok(()),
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
                // The population is one batch the caller sorts: its primary key is read per row.
                if !rows.is_empty() {
                    f(OrderBatch {
                        primary: PrimaryKey::PerRow,
                        rows,
                    })?;
                }
                Ok(())
            }
            OrderPlan::StreamPostings { population } => {
                let outcome = produce(ctx, population, input, filter, stats)?;
                let Some(population) = OrderPopulation::of(&outcome) else {
                    return Ok(());
                };
                self.stream_ordered(ctx, order_by, filter, population, f)
            }
        }
    }

    /// Every batch of `population` in primary-key order, from attribute postings.
    fn stream_ordered(
        &self,
        ctx: &PlanContext<'_>,
        order_by: &[OrderBySpec],
        filter: Option<&FilterQuery>,
        population: OrderPopulation<'_>,
        f: &mut dyn FnMut(OrderBatch) -> Result<bool>,
    ) -> Result<()> {
        let filter = filter.map(FilterQuery::filter);
        let primary = &order_by[0];

        if primary.nulls == NullsOrder::First {
            let rows = null_primary_rows(ctx, primary, filter)?;
            if !rows.is_empty()
                && !f(OrderBatch {
                    primary: PrimaryKey::Null,
                    rows,
                })?
            {
                return Ok(());
            }
        }

        let mut stopped = false;
        self.stream_value_groups(ctx, primary, population, &mut |value, rows| {
            let keep_going = f(OrderBatch {
                primary: PrimaryKey::Value(value),
                rows,
            })?;
            stopped = !keep_going;
            Ok(keep_going)
        })?;

        if !stopped && primary.nulls == NullsOrder::Last {
            let rows = null_primary_rows(ctx, primary, filter)?;
            if !rows.is_empty() {
                f(OrderBatch {
                    primary: PrimaryKey::Null,
                    rows,
                })?;
            }
        }
        Ok(())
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

    /// The best `limit` rows of `batch` by `order_by` then `DocId`, best first.
    ///
    /// A [`PrimaryKey::Value`] batch already knows its primary key, so only the remaining
    /// sort keys are read.
    pub(crate) fn sort_batch(
        &self,
        ctx: &PlanContext<'_>,
        order_by: &[OrderBySpec],
        batch: &OrderBatch,
        limit: usize,
    ) -> Result<Vec<SortedRow>> {
        let reader = ColumnReader::new(ctx);
        let known = match &batch.primary {
            PrimaryKey::Value(v) => Some(v),
            PrimaryKey::Null => Some(&ScalarValue::Null),
            PrimaryKey::PerRow => None,
        };
        sort_rows_with_reader(
            &self.storage,
            &self.schema,
            &reader,
            order_by,
            known,
            &batch.rows,
            limit,
        )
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

/// How a batch of rows relates to the primary sort key.
#[derive(Debug, Clone)]
pub(crate) enum PrimaryKey {
    /// Every row has this primary value.
    Value(ScalarValue),
    /// No row has a primary value.
    Null,
    /// Rows differ; the primary value is read per row.
    PerRow,
}

/// Rows an ordered walk visits together.
///
/// ```text
/// OrderBatch { primary: Value(Uint(7)), rows: [r4, r9, r2] }   // every row has price 7
/// ```
#[derive(Debug, Clone)]
pub(crate) struct OrderBatch {
    /// What the batch knows about its rows' primary key.
    pub primary: PrimaryKey,
    /// The rows, unsorted.
    pub rows: Vec<RowId>,
}

/// A row with its document id and sort-key tuple.
///
/// ```text
/// SortedRow { row: r4, doc: DocId(81), keys: [Uint(7), String("b")] }
/// ```
#[derive(Debug, Clone)]
pub(crate) struct SortedRow {
    /// The row.
    pub row: RowId,
    /// The row's document.
    pub doc: DocId,
    /// One value per `order_by` entry, `Null` where the row has none.
    pub keys: Vec<ScalarValue>,
}

impl SortedRow {
    /// The public result for this row.
    pub(crate) fn into_result(self) -> OrderedResult {
        OrderedResult {
            id: self.doc,
            sort_values: self.keys,
        }
    }
}

/// Compact sort value for a dictionary-encoded `String` column.
///
/// ```text
/// Dict { chunk_idx: 0, code: 42 }   // code in the batch's dictionary table
/// Raw(3)                           // index into the raw fallback string pool
/// ```
#[derive(Debug, Clone, Copy)]
enum DictSortVal {
    /// Dictionary code from the `chunk_idx`-th dictionary in the batch table.
    Dict { chunk_idx: u16, code: u32 },
    /// Raw/open-segment string at `index` in the fallback pool.
    Raw(u32),
}

/// Loaded sort-key column for the in-memory `ORDER BY` path.
enum SortColumn {
    /// Non-dictionary attribute, read into borrowed-from-row owned scalars once.
    Scalar(Vec<Option<ScalarValue>>),
    /// Dictionary-encoded string attribute stored as compact codes until materialization.
    DictString(DictStringColumn),
}

/// Compact dictionary-string sort buffer for one sort column.
struct DictStringColumn {
    /// Per row compact value (`None` when null/missing).
    vals: Vec<Option<DictSortVal>>,
    /// Dictionaries referenced by `DictSortVal::Dict`.
    dicts: Vec<Arc<ColumnDict>>,
    /// Raw strings for raw blocks and open-segment fallback rows.
    raw: Vec<String>,
    /// True when every non-null value is a code in one sorted dictionary.
    single_sorted_chunk: bool,
}

impl SortColumn {
    fn is_null(&self, row_idx: usize) -> bool {
        match self {
            Self::Scalar(vals) => vals[row_idx].is_none(),
            Self::DictString(col) => col.vals[row_idx].is_none(),
        }
    }

    fn cmp_non_null(&self, a: usize, b: usize) -> Ordering {
        match self {
            Self::Scalar(vals) => {
                let x = vals[a].as_ref().expect("non-null sort value");
                let y = vals[b].as_ref().expect("non-null sort value");
                scalar_cmp(x, y)
            }
            Self::DictString(col) => {
                let x = col.vals[a].expect("non-null sort value");
                let y = col.vals[b].expect("non-null sort value");
                match (x, y) {
                    (
                        DictSortVal::Dict {
                            chunk_idx: ca,
                            code: xa,
                        },
                        DictSortVal::Dict {
                            chunk_idx: cb,
                            code: xb,
                        },
                    ) => {
                        if col.single_sorted_chunk
                            || (ca == cb && col.dicts[ca as usize].is_sorted())
                        {
                            xa.cmp(&xb)
                        } else {
                            let da = col.dicts[ca as usize]
                                .get(xa)
                                .expect("validated dictionary code");
                            let db = col.dicts[cb as usize]
                                .get(xb)
                                .expect("validated dictionary code");
                            da.cmp(db)
                        }
                    }
                    (DictSortVal::Dict { chunk_idx, code }, DictSortVal::Raw(idx)) => col.dicts
                        [chunk_idx as usize]
                        .get(code)
                        .expect("validated dictionary code")
                        .cmp(col.raw[idx as usize].as_bytes()),
                    (DictSortVal::Raw(idx), DictSortVal::Dict { chunk_idx, code }) => col.raw
                        [idx as usize]
                        .as_bytes()
                        .cmp(
                            col.dicts[chunk_idx as usize]
                                .get(code)
                                .expect("validated dictionary code"),
                        ),
                    (DictSortVal::Raw(x), DictSortVal::Raw(y)) => {
                        col.raw[x as usize].as_bytes().cmp(col.raw[y as usize].as_bytes())
                    }
                }
            }
        }
    }

    fn materialize(&self, row_idx: usize) -> ScalarValue {
        match self {
            Self::Scalar(vals) => vals[row_idx].clone().unwrap_or(ScalarValue::Null),
            Self::DictString(col) => match col.vals[row_idx] {
                None => ScalarValue::Null,
                Some(DictSortVal::Dict { chunk_idx, code }) => ScalarValue::String(
                    col.dicts[chunk_idx as usize]
                        .get_str(code)
                        .expect("validated dictionary code")
                        .to_owned(),
                ),
                Some(DictSortVal::Raw(idx)) => {
                    ScalarValue::String(col.raw[idx as usize].clone())
                }
            },
        }
    }
}

fn read_dict_sort_column(
    reader: &ColumnReader<'_>,
    attr_id: AttrId,
    rows: &[RowId],
) -> Result<DictStringColumn> {
    let (chunks, fallback_indices) = reader.load_column_chunks(attr_id, rows)?;
    let mut vals: Vec<Option<DictSortVal>> = vec![None; rows.len()];
    let mut dicts: Vec<Arc<ColumnDict>> = Vec::new();
    let mut raw: Vec<String> = Vec::new();
    let mut scratch: Vec<u8> = Vec::new();
    for chunk in &chunks {
        let views = chunk.views()?;
        let chunk_idx = match chunk.dict_arc().cloned() {
            Some(dict) => {
                let idx = u16::try_from(dicts.len()).map_err(|_| {
                    TreeError::InvariantViolation("too many dictionaries in ORDER BY batch".into())
                })?;
                dicts.push(dict);
                Some(idx)
            }
            None => None,
        };
        for (bi, opt_view) in views.iter().enumerate() {
            let Some(view) = *opt_view else {
                continue;
            };
            let row_range = chunk.row_range(bi);
            if view.is_dict() {
                let dict_idx = chunk_idx.ok_or_else(|| {
                    TreeError::CorruptedData(
                        "dictionary-encoded ColumnBlock requires a ColumnDict".into(),
                    )
                })?;
                let dict = &dicts[dict_idx as usize];
                let codes = view.dict_codes().ok_or_else(|| {
                    TreeError::CorruptedData("invalid dictionary ColumnBlock width".into())
                })?;
                for ri in row_range {
                    let slot = rows[ri].slot();
                    if !view.is_present(slot) {
                        continue;
                    }
                    let code = codes.code_at(slot).ok_or_else(|| {
                        TreeError::CorruptedData(
                            "dictionary-encoded ColumnBlock present slot missing code".into(),
                        )
                    })?;
                    if dict.get(code).is_none() {
                        return Err(TreeError::CorruptedData(format!(
                            "ColumnBlock dictionary code {code} out of range for dictionary of {} entries",
                            dict.len()
                        )));
                    }
                    vals[ri] = Some(DictSortVal::Dict {
                        chunk_idx: dict_idx,
                        code,
                    });
                }
            } else if view.is_fsst() {
                // Dictionary+FSST chunk that fell back to FSST: decode candidate slots
                // into the scratch buffer and pool each distinct row's string once.
                let table = chunk.fsst().ok_or_else(|| {
                    TreeError::CorruptedData(
                        "FSST-encoded ColumnBlock requires a ColumnFsstTable".into(),
                    )
                })?;
                for ri in row_range {
                    let slot = rows[ri].slot();
                    if !view.is_present(slot) {
                        continue;
                    }
                    let comp = view.fsst_bytes_at(slot).ok_or_else(|| {
                        TreeError::CorruptedData(
                            "FSST-encoded ColumnBlock present slot missing bytes".into(),
                        )
                    })?;
                    let text = {
                        let decoded = table.decompress_into(comp, &mut scratch)?;
                        decoded.to_owned()
                    };
                    let idx = u32::try_from(raw.len()).map_err(|_| {
                        TreeError::InvariantViolation("too many raw strings in ORDER BY batch".into())
                    })?;
                    raw.push(text);
                    vals[ri] = Some(DictSortVal::Raw(idx));
                }
            } else {
                for ri in row_range {
                    let slot = rows[ri].slot();
                    if !view.is_present(slot) {
                        continue;
                    }
                    let bytes = view.get_str(slot).expect("present string slot has bytes");
                    let s = std::str::from_utf8(bytes).map_err(|e| {
                        TreeError::CorruptedData(format!("column string utf8: {e}"))
                    })?;
                    let idx = u32::try_from(raw.len()).map_err(|_| {
                        TreeError::InvariantViolation("too many raw strings in ORDER BY batch".into())
                    })?;
                    raw.push(s.to_owned());
                    vals[ri] = Some(DictSortVal::Raw(idx));
                }
            }
        }
    }
    if !fallback_indices.is_empty() {
        let fb_rows: Vec<RowId> = fallback_indices.iter().map(|&i| rows[i]).collect();
        let mut fb_vals = Vec::with_capacity(fb_rows.len());
        reader.read_scalars(attr_id, &fb_rows, &mut fb_vals)?;
        for (ri, val) in fallback_indices.into_iter().zip(fb_vals) {
            match val {
                None | Some(ScalarValue::Null) => {}
                Some(ScalarValue::String(s)) => {
                    let idx = u32::try_from(raw.len()).map_err(|_| {
                        TreeError::InvariantViolation(
                            "too many raw strings in ORDER BY batch".into(),
                        )
                    })?;
                    raw.push(s);
                    vals[ri] = Some(DictSortVal::Raw(idx));
                }
                Some(other) => {
                    return Err(TreeError::InvariantViolation(format!(
                        "unexpected non-string sort value {other:?}"
                    )));
                }
            }
        }
    }
    let mut single_chunk: Option<u16> = None;
    let mut single = true;
    for val in vals.iter().flatten() {
        match *val {
            DictSortVal::Dict { chunk_idx, .. } => {
                if let Some(cur) = single_chunk {
                    if cur != chunk_idx {
                        single = false;
                        break;
                    }
                } else {
                    single_chunk = Some(chunk_idx);
                }
            }
            DictSortVal::Raw(_) => {
                single = false;
                break;
            }
        }
    }
    let single_sorted_chunk =
        single && single_chunk.is_some_and(|idx| dicts[idx as usize].is_sorted());
    Ok(DictStringColumn {
        vals,
        dicts,
        raw,
        single_sorted_chunk,
    })
}

fn cmp_row_indices(
    order_by: &[OrderBySpec],
    skip: usize,
    columns: &[SortColumn],
    doc_ids: &[DocId],
    a: usize,
    b: usize,
) -> Ordering {
    for (j, column) in columns.iter().enumerate() {
        let spec = &order_by[skip + j];
        let ord = match (column.is_null(a), column.is_null(b)) {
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
                let o = column.cmp_non_null(a, b);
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
    doc_ids[a].cmp(&doc_ids[b])
}

/// The best `limit` of `rows` by `order_by` then `DocId`. `known_primary` is the value every
/// row has for `order_by[0]`, when the caller knows it, so that column is not read.
#[allow(clippy::too_many_arguments)]
fn sort_rows_with_reader(
    storage: &izzydb_storage::Storage,
    schema: &CollectionSchema,
    reader: &ColumnReader<'_>,
    order_by: &[OrderBySpec],
    known_primary: Option<&ScalarValue>,
    rows: &[RowId],
    limit: usize,
) -> Result<Vec<SortedRow>> {
    if limit == 0 || rows.is_empty() {
        return Ok(Vec::new());
    }
    let mut sorted_rows = rows.to_vec();
    sorted_rows.sort_unstable();
    sorted_rows.dedup();

    let doc_ids = RowResolver::resolve_all(storage, &sorted_rows)?;
    let skip = usize::from(known_primary.is_some());
    let attr_ids: Vec<AttrId> = order_by[skip..]
        .iter()
        .map(|s| schema.get_by_name(&s.attr).map(|e| e.id).unwrap_or_default())
        .collect();

    let mut columns = Vec::with_capacity(attr_ids.len());
    for &attr_id in &attr_ids {
        let is_dict = schema
            .get_by_id(attr_id)
            .is_some_and(|entry| entry.dictionary);
        if is_dict {
            columns.push(SortColumn::DictString(read_dict_sort_column(
                reader,
                attr_id,
                &sorted_rows,
            )?));
        } else {
            let mut col = Vec::with_capacity(sorted_rows.len());
            reader.read_scalars(attr_id, &sorted_rows, &mut col)?;
            columns.push(SortColumn::Scalar(col));
        }
    }

    let mut indices: Vec<usize> = (0..sorted_rows.len()).collect();
    let cmp = |&a: &usize, &b: &usize| {
        cmp_row_indices(order_by, skip, &columns, &doc_ids, a, b)
    };
    if indices.len() > limit {
        indices.select_nth_unstable_by(limit - 1, cmp);
        indices.truncate(limit);
    }
    indices.sort_by(cmp);

    let mut items = Vec::with_capacity(indices.len());
    for idx in indices {
        let mut keys = Vec::with_capacity(order_by.len());
        if let Some(known) = known_primary {
            keys.push(known.clone());
        }
        for column in &columns {
            keys.push(column.materialize(idx));
        }
        items.push(SortedRow {
            row: sorted_rows[idx],
            doc: doc_ids[idx],
            keys,
        });
    }
    Ok(items)
}
