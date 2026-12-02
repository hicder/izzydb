//! Aggregation execution: standalone `Collection::group_by` and the per-group aggregations
//! attached to grouped searches.

use std::collections::{BTreeMap, HashMap};

use izzydb_core::config::{AttrId, RowId};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::facet::FacetSpec;
use izzydb_core::filter::Filter;
use izzydb_core::group_by::{
    AggregateKind, AggregateScope, AggregateValue, GroupAggregateSpec, GroupBySpec,
    GroupNullPolicy, GroupedAggregateResponse,
};
use izzydb_core::rowset::RowSet;
use izzydb_core::schema::ScalarValue;

use super::accum::{AggPlan, FinishedGroup, GroupAcc, sort_groups};
use super::collector::CollectedGroup;
use super::key::{
    GroupKeyId, KeyEncoder, is_null_keyed, key_at, read_columns, read_columns_any_order,
};
use crate::attr_reader::ColumnReader;
use crate::collection::Collection;
use crate::facet::Population;
use crate::filter_plan::{Resolved, materialize, produce, resolve_adaptive};
use crate::planner::{
    CostParams, ExecStats, FilterQuery, GroupAggPlan, PlanContext, PlanNode, materialize_filter,
    plan_group_aggregate,
};

/// Rows read per batch while streaming a population.
const SCAN_CHUNK: usize = 1024;

/// Largest composite-key group set narrowed with a generated key filter; more groups scan the
/// whole population instead of building a very wide `OR`.
const MAX_KEY_FILTER_GROUPS: usize = 256;

/// Call `f` with consecutive batches of `rows` in `RowId` order.
fn for_each_chunk(rows: &RowSet, mut f: impl FnMut(&[RowId]) -> Result<()>) -> Result<()> {
    let mut chunk: Vec<RowId> = Vec::with_capacity(SCAN_CHUNK);
    for row in rows.iter() {
        chunk.push(row);
        if chunk.len() == SCAN_CHUNK {
            f(&chunk)?;
            chunk.clear();
        }
    }
    if !chunk.is_empty() {
        f(&chunk)?;
    }
    Ok(())
}

impl Collection {
    /// Plan and run a standalone grouped aggregation against `ctx`. `spec` must be validated.
    pub(crate) fn group_by_in(
        &self,
        ctx: &PlanContext<'_>,
        filter: Option<&FilterQuery>,
        spec: &GroupAggregateSpec,
        stats: &mut ExecStats,
    ) -> Result<GroupedAggregateResponse> {
        let plan = plan_group_aggregate(ctx, &CostParams::DEFAULT, filter, spec)?;
        let Resolved { node, input } = resolve_adaptive(ctx, &plan, filter, stats, |_| true)?;
        let groups = match node {
            PlanNode::Empty => Vec::new(),
            PlanNode::GroupAgg(group_plan) => {
                stats.group_strategy = Some(group_plan.name());
                match group_plan {
                    GroupAggPlan::GlobalCounts => count_groups(ctx, spec, None, stats)?,
                    GroupAggPlan::PostingIntersect { population } => {
                        let outcome = produce(ctx, population, input, filter, stats)?;
                        let rows = materialize(ctx, &outcome)?;
                        if rows.is_empty() {
                            Vec::new()
                        } else {
                            count_groups(ctx, spec, Some(&rows), stats)?
                        }
                    }
                    GroupAggPlan::HashAggregate { population } => {
                        let outcome = produce(ctx, population, input, filter, stats)?;
                        let rows = materialize(ctx, &outcome)?;
                        hash_aggregate(ctx, spec, &rows)?
                    }
                }
            }
            other => {
                return Err(TreeError::InvariantViolation(format!(
                    "group_by cannot run plan {other:?}"
                )));
            }
        };
        Ok(finish_aggregate(spec, groups))
    }
}

/// Apply `min_count`, ordering and `limit` to the groups of an aggregation.
fn finish_aggregate(
    spec: &GroupAggregateSpec,
    mut groups: Vec<FinishedGroup>,
) -> GroupedAggregateResponse {
    groups.retain(|g| g.rows >= spec.min_count.max(1));
    let total_groups = groups.len() as u64;
    let total_rows = groups.iter().map(|g| g.rows).sum();
    sort_groups(&mut groups, &spec.sort);
    if let Some(limit) = spec.limit {
        groups.truncate(limit);
    }
    GroupedAggregateResponse {
        groups: groups
            .into_iter()
            .map(|g| izzydb_core::group_by::AggregateGroup {
                key: g.key,
                aggregates: g.aggregates,
            })
            .collect(),
        total_groups,
        total_rows,
    }
}

/// Group sizes of one filterable attribute from the faceting engine, which answers from live
/// global counts when `population` is `None` and from posting intersections otherwise.
fn count_groups(
    ctx: &PlanContext<'_>,
    spec: &GroupAggregateSpec,
    population: Option<&RowSet>,
    stats: &mut ExecStats,
) -> Result<Vec<FinishedGroup>> {
    let attr = &spec.attrs[0];
    let facet = FacetSpec::terms(attr.clone())
        .with_limit(usize::MAX)
        .with_missing();
    let population = match population {
        Some(rows) => Population::RowSet(rows),
        None => Population::Query {
            filter: None,
            rank_bm: None,
        },
    };
    let (results, _) = crate::facet::compute_facets(ctx, &[facet], population, stats)?;
    let terms = results.terms(attr).ok_or_else(|| {
        TreeError::InvariantViolation(format!("terms facet for '{attr}' was not computed"))
    })?;
    let mut groups: Vec<FinishedGroup> = terms
        .buckets
        .iter()
        .map(|b| count_group(spec, b.value.clone(), b.count))
        .collect();
    if spec.null_policy == GroupNullPolicy::Group && terms.missing_count > 0 {
        groups.push(count_group(spec, ScalarValue::Null, terms.missing_count));
    }
    Ok(groups)
}

/// A group of `rows` documents sharing `key`, with aggregates derived from the count and key.
fn count_group(spec: &GroupAggregateSpec, key: ScalarValue, rows: u64) -> FinishedGroup {
    let null = matches!(key, ScalarValue::Null);
    let value = |kind: &AggregateKind| match kind {
        AggregateKind::Count => AggregateValue::Count(rows),
        AggregateKind::CountPresent(_) => AggregateValue::Count(if null { 0 } else { rows }),
        AggregateKind::Min(_) => AggregateValue::Min((!null).then(|| key.clone())),
        AggregateKind::Max(_) => AggregateValue::Max((!null).then(|| key.clone())),
        AggregateKind::Sum(_) | AggregateKind::Avg(_) => {
            unreachable!("planner routes Sum/Avg to HashAggregate")
        }
    };
    FinishedGroup {
        aggregates: spec
            .aggregates
            .iter()
            .map(|a| (a.alias.clone(), value(&a.kind)))
            .collect(),
        key: vec![key],
        rows,
    }
}

/// Resolve `names` to attribute ids.
fn attr_ids(ctx: &PlanContext<'_>, names: &[String]) -> Result<Vec<AttrId>> {
    names
        .iter()
        .map(|n| {
            ctx.schema
                .get_by_name(n)
                .map(|e| e.id)
                .ok_or_else(|| TreeError::InvalidQuery(format!("unknown attribute '{n}'")))
        })
        .collect()
}

/// The attributes to read for a query: the key columns, then any aggregate attributes not
/// already among them, with the position of each aggregate attribute in the result.
fn read_plan(key_ids: &[AttrId], agg: &AggPlan) -> (Vec<AttrId>, Vec<usize>) {
    let mut read = key_ids.to_vec();
    let positions = agg
        .attrs
        .iter()
        .map(|a| match read.iter().position(|r| r == a) {
            Some(p) => p,
            None => {
                read.push(*a);
                read.len() - 1
            }
        })
        .collect();
    (read, positions)
}

/// Fold every row of `rows` into per-group accumulators.
fn hash_aggregate(
    ctx: &PlanContext<'_>,
    spec: &GroupAggregateSpec,
    rows: &RowSet,
) -> Result<Vec<FinishedGroup>> {
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let key_ids = attr_ids(ctx, &spec.attrs)?;
    let plan = AggPlan::new(ctx.schema, &spec.aggregates)?;
    let (read, positions) = read_plan(&key_ids, &plan);
    let nkeys = key_ids.len();
    let reader = ColumnReader::new(ctx);
    let mut encoder = KeyEncoder::new(ctx.schema, &spec.attrs)?;
    let mut index: HashMap<GroupKeyId, usize> = HashMap::new();
    let mut groups: Vec<(Vec<ScalarValue>, GroupAcc)> = Vec::new();
    for_each_chunk(rows, |chunk| {
        let cols = read_columns(&reader, &read, chunk)?;
        let mut values: Vec<Option<&ScalarValue>> = Vec::with_capacity(positions.len());
        for i in 0..chunk.len() {
            if spec.null_policy == GroupNullPolicy::Exclude
                && cols[..nkeys].iter().any(|c| c[i].is_none())
            {
                continue;
            }
            let id = encoder.encode_with(nkeys, |c| cols[c][i].as_ref());
            let slot = *index.entry(id).or_insert_with(|| {
                groups.push((key_at(&cols[..nkeys], i), GroupAcc::new(&plan)));
                groups.len() - 1
            });
            values.clear();
            values.extend(positions.iter().map(|&p| cols[p][i].as_ref()));
            groups[slot].1.add(&plan, &values);
        }
        Ok(())
    })?;
    Ok(groups
        .into_iter()
        .map(|(key, acc)| FinishedGroup {
            key,
            rows: acc.rows(),
            aggregates: acc.finish(&plan),
        })
        .collect())
}

// -------------------------------------------------------------------------------------------
// Aggregations attached to grouped searches
// -------------------------------------------------------------------------------------------

/// The documents a grouped search's aggregations cover under
/// [`AggregateScope::MatchedPopulation`].
///
/// ```text
/// // query_grouped(rank_by, Some(&tenant_7), spec)
/// MatchedPopulation { filter: Some(tenant = 7), rank: Some(|| rows with score > 0) }
/// ```
pub(crate) struct MatchedPopulation<'a> {
    /// The query's filter; every live row when `None`.
    pub filter: Option<&'a FilterQuery>,
    /// Computes the rows the query's rank expression matches, for lexical queries. It runs
    /// only when the aggregations need it.
    pub rank: Option<&'a dyn Fn() -> Result<RowSet>>,
}

/// Aggregate values of each group, aligned with `groups`.
///
/// `GroupHits` aggregates the returned hits; `MatchedPopulation` aggregates every document of
/// the group that matches the query. Singleton null groups hold one document, so both scopes
/// agree for them.
pub(crate) fn attach_aggregates<H>(
    ctx: &PlanContext<'_>,
    spec: &GroupBySpec,
    groups: &[CollectedGroup<H>],
    population: &MatchedPopulation<'_>,
    stats: &mut ExecStats,
) -> Result<Vec<BTreeMap<String, AggregateValue>>> {
    if spec.aggregates.is_empty() || groups.is_empty() {
        return Ok(vec![BTreeMap::new(); groups.len()]);
    }
    let plan = AggPlan::new(ctx.schema, &spec.aggregates)?;
    let reader = ColumnReader::new(ctx);
    let hits_only = |subset: &[&CollectedGroup<H>]| aggregate_hits(&reader, &plan, subset);

    if spec.aggregate_scope == AggregateScope::GroupHits {
        let all: Vec<&CollectedGroup<H>> = groups.iter().collect();
        return hits_only(&all);
    }

    let mut out: Vec<Option<BTreeMap<String, AggregateValue>>> = vec![None; groups.len()];
    let singletons: Vec<usize> = (0..groups.len()).filter(|&i| groups[i].singleton).collect();
    let singleton_groups: Vec<&CollectedGroup<H>> =
        singletons.iter().map(|&i| &groups[i]).collect();
    for (&i, aggs) in singletons.iter().zip(hits_only(&singleton_groups)?) {
        out[i] = Some(aggs);
    }

    let regular: Vec<usize> = (0..groups.len())
        .filter(|&i| !groups[i].singleton)
        .collect();
    if !regular.is_empty() {
        let key_ids = attr_ids(ctx, &spec.attrs)?;
        let mut rows = matched_rows(ctx, spec, groups, &regular, population, stats)?;
        if let Some(rank) = population.rank {
            rows = rows.and(&rank()?);
        }
        let (read, positions) = read_plan(&key_ids, &plan);
        let nkeys = key_ids.len();
        let mut encoder = KeyEncoder::new(ctx.schema, &spec.attrs)?;
        let mut slot_of: HashMap<&GroupKeyId, usize> = HashMap::with_capacity(regular.len());
        for (pos, &i) in regular.iter().enumerate() {
            slot_of.insert(&groups[i].id, pos);
        }
        let mut accs: Vec<GroupAcc> = regular.iter().map(|_| GroupAcc::new(&plan)).collect();
        for_each_chunk(&rows, |chunk| {
            let cols = read_columns(&reader, &read, chunk)?;
            let mut values: Vec<Option<&ScalarValue>> = Vec::with_capacity(positions.len());
            for (i, _) in chunk.iter().enumerate() {
                let id = encoder.encode_with(nkeys, |c| cols[c][i].as_ref());
                let Some(&pos) = slot_of.get(&id) else {
                    continue;
                };
                values.clear();
                values.extend(positions.iter().map(|&p| cols[p][i].as_ref()));
                accs[pos].add(&plan, &values);
            }
            Ok(())
        })?;
        for (&i, acc) in regular.iter().zip(accs) {
            out[i] = Some(acc.finish(&plan));
        }
    }
    Ok(out.into_iter().map(Option::unwrap_or_default).collect())
}

/// Aggregate the hits of each group in `groups`.
fn aggregate_hits<H>(
    reader: &ColumnReader<'_>,
    plan: &AggPlan,
    groups: &[&CollectedGroup<H>],
) -> Result<Vec<BTreeMap<String, AggregateValue>>> {
    let rows: Vec<RowId> = groups.iter().flat_map(|g| g.rows.iter().copied()).collect();
    let cols = read_columns_any_order(reader, &plan.attrs, &rows)?;
    let mut at = 0;
    let mut values: Vec<Option<&ScalarValue>> = Vec::with_capacity(plan.attrs.len());
    Ok(groups
        .iter()
        .map(|g| {
            let mut acc = GroupAcc::new(plan);
            for _ in &g.rows {
                values.clear();
                values.extend(cols.iter().map(|c| c[at].as_ref()));
                acc.add(plan, &values);
                at += 1;
            }
            acc.finish(plan)
        })
        .collect())
}

/// The rows the aggregations of the `regular` groups may need: the query's filter matches,
/// narrowed to the winning keys when every key attribute is filterable.
fn matched_rows<H>(
    ctx: &PlanContext<'_>,
    spec: &GroupBySpec,
    groups: &[CollectedGroup<H>],
    regular: &[usize],
    population: &MatchedPopulation<'_>,
    stats: &mut ExecStats,
) -> Result<RowSet> {
    let filterable = spec
        .attrs
        .iter()
        .all(|a| ctx.schema.get_by_name(a).is_some_and(|e| e.filterable));
    let narrow = filterable && (spec.attrs.len() == 1 || regular.len() <= MAX_KEY_FILTER_GROUPS);
    if narrow {
        let keys: Vec<&[ScalarValue]> = regular.iter().map(|&i| groups[i].key.as_slice()).collect();
        let key_filter = winning_key_filter(&spec.attrs, &keys);
        let combined = match population.filter {
            Some(f) => Filter::And(vec![f.filter().clone(), key_filter]),
            None => key_filter,
        };
        return materialize_filter(ctx, &combined);
    }
    Ok(match population.filter {
        Some(f) => materialize(ctx, f.execute(ctx, stats)?)?.into_owned(),
        None => RowSet::from_all_live(&*ctx.snap),
    })
}

/// A filter matching exactly the documents whose key is one of `keys`.
fn winning_key_filter(attrs: &[String], keys: &[&[ScalarValue]]) -> Filter {
    if let [attr] = attrs {
        let mut branches = Vec::new();
        let values: Vec<ScalarValue> = keys
            .iter()
            .filter(|k| !is_null_keyed(k))
            .map(|k| k[0].clone())
            .collect();
        if !values.is_empty() {
            branches.push(Filter::In(attr.clone(), values));
        }
        if keys.iter().any(|k| is_null_keyed(k)) {
            branches.push(Filter::IsNull(attr.clone()));
        }
        return one_of(Filter::Or, branches);
    }
    let branches = keys
        .iter()
        .map(|key| {
            let terms = attrs
                .iter()
                .zip(key.iter())
                .map(|(attr, value)| match value {
                    ScalarValue::Null => Filter::IsNull(attr.clone()),
                    v => Filter::Eq(attr.clone(), v.clone()),
                })
                .collect();
            one_of(Filter::And, terms)
        })
        .collect();
    one_of(Filter::Or, branches)
}

/// `combine(children)`, or the lone child.
fn one_of(combine: fn(Vec<Filter>) -> Filter, mut children: Vec<Filter>) -> Filter {
    if children.len() == 1 {
        children.remove(0)
    } else {
        combine(children)
    }
}
