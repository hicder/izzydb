//! Row-source planning: which postings, ranges and residuals answer a filter.

use izzydb_core::error::Result;
use izzydb_core::filter::Filter;
use izzydb_core::schema::{AttributeType, ColumnStorage, SchemaEntry};
use izzydb_storage::codec::{encode_present_attr_key, encode_scalar_attr_key};
use roaring::RoaringBitmap;

use super::context::PlanContext;
use super::cost::CostParams;
use super::estimate::{Estimator, in_keys};
use super::keys::{EncodedRange, lookup};
use super::logical::{ExprKind, FilterExpr};
use super::physical::{RangeAccess, RangeAccessPlan, ResidualEval, ResidualPlan, RowSource};
use crate::detached::filter_mentions_detached;
use crate::filter_plan::filter_is_columnar_scalar_only;

/// Evaluators for a residual that is materialized, per segment class.
pub(crate) fn plan_residual(ctx: &PlanContext<'_>, filter: Filter) -> ResidualPlan {
    let detached = filter_mentions_detached(ctx.schema, &filter);
    let columnar = !detached && filter_is_columnar_scalar_only(ctx.schema, &filter);
    let eval = ctx
        .seg_classes()
        .iter()
        .map(|(_, class, _)| {
            if detached {
                ResidualEval::MixedDetached
            } else if columnar && class.has_columns {
                ResidualEval::ColumnBlocks
            } else {
                ResidualEval::RowView
            }
        })
        .collect();
    ResidualPlan { filter, eval }
}

/// Plan the row source for `node`. Reads value counts and zone maps, never postings or rows.
///
/// A predicate whose estimate exceeds the materialization limit becomes a residual; an `And`
/// intersects what it can from postings and leaves the rest as one residual over that seed.
pub(crate) fn plan_rows(
    ctx: &PlanContext<'_>,
    params: &CostParams,
    estimator: &mut Estimator,
    node: &FilterExpr,
) -> Result<RowSource> {
    let limit = estimator.limit;
    match &node.kind {
        ExprKind::All => Ok(RowSource::AllLive),
        ExprKind::Empty => Ok(RowSource::Empty),
        ExprKind::Eq { .. }
        | ExprKind::In { .. }
        | ExprKind::IsNotNull { .. }
        | ExprKind::IsNull { .. }
        | ExprKind::Range { .. }
        | ExprKind::Fts { .. } => {
            let est = estimator.estimate(ctx, node)?;
            if est == 0 {
                return Ok(RowSource::Empty);
            }
            if est > limit {
                return Ok(lazy(ctx, node, est));
            }
            plan_leaf(ctx, params, node, est)
        }
        ExprKind::Not(child) => {
            // A `Not` estimate is a lower bound (it subtracts an upper bound for the child),
            // so zero must not be treated as empty.
            let est = estimator.estimate(ctx, node)?;
            if est > limit {
                return Ok(lazy(ctx, node, est));
            }
            Ok(match plan_rows(ctx, params, estimator, child)? {
                RowSource::Empty => RowSource::AllLive,
                RowSource::AllLive => RowSource::Empty,
                RowSource::Residual { .. } => lazy(ctx, node, est),
                inner => RowSource::Complement {
                    est,
                    inner: Box::new(inner),
                },
            })
        }
        ExprKind::And(children) => plan_and(ctx, params, estimator, node, children),
        ExprKind::Or(children) => {
            // As with `And`, a zero estimate from a `Not` child is not proof of emptiness.
            let est = estimator.estimate(ctx, node)?;
            if est > limit {
                return Ok(lazy(ctx, node, est));
            }
            let mut sources = Vec::with_capacity(children.len());
            for child in children {
                match plan_rows(ctx, params, estimator, child)? {
                    RowSource::AllLive => return Ok(RowSource::AllLive),
                    RowSource::Empty => {}
                    RowSource::Residual { .. } => return Ok(lazy(ctx, node, est)),
                    source => sources.push(source),
                }
            }
            Ok(match sources.len() {
                0 => RowSource::Empty,
                1 => sources.remove(0),
                _ => RowSource::Union {
                    est,
                    children: sources,
                },
            })
        }
    }
}

/// A residual over every live row.
fn lazy(ctx: &PlanContext<'_>, node: &FilterExpr, est: u64) -> RowSource {
    RowSource::Residual {
        input: Box::new(RowSource::AllLive),
        residual: plan_residual(ctx, node.orig.clone()),
        est,
    }
}

fn plan_and(
    ctx: &PlanContext<'_>,
    params: &CostParams,
    estimator: &mut Estimator,
    node: &FilterExpr,
    children: &[FilterExpr],
) -> Result<RowSource> {
    let mut estimated = Vec::with_capacity(children.len());
    for child in children {
        // No short-circuit on zero: `Not` estimates are lower bounds.
        estimated.push((estimator.estimate(ctx, child)?, child));
    }
    estimated.sort_unstable_by_key(|&(est, _)| est);

    let mut inputs: Vec<RowSource> = Vec::new();
    let mut residuals: Vec<Filter> = Vec::new();
    let mut min_est = ctx.live_rows();
    for (est, child) in estimated {
        min_est = min_est.min(est);
        // Always try the first child so the residual gets a seed whenever one exists.
        if est > estimator.limit && !inputs.is_empty() {
            residuals.push(child.orig.clone());
            continue;
        }
        match plan_rows(ctx, params, estimator, child)? {
            RowSource::Empty => return Ok(RowSource::Empty),
            RowSource::AllLive => {}
            RowSource::Residual {
                input, residual, ..
            } => {
                if !matches!(*input, RowSource::AllLive) {
                    inputs.push(*input);
                }
                residuals.push(residual.filter);
            }
            source => inputs.push(source),
        }
    }

    let input = match inputs.len() {
        0 => RowSource::AllLive,
        1 => inputs.remove(0),
        _ => RowSource::Intersect {
            est: min_est,
            children: inputs,
        },
    };
    if residuals.is_empty() {
        return Ok(input);
    }
    let filter = if residuals.len() == 1 {
        residuals.remove(0)
    } else if residuals.len() == children.len() {
        node.orig.clone()
    } else {
        Filter::And(residuals)
    };
    Ok(RowSource::Residual {
        input: Box::new(input),
        residual: plan_residual(ctx, filter),
        est: min_est,
    })
}

/// Plan a leaf predicate that is answered from postings.
fn plan_leaf(
    ctx: &PlanContext<'_>,
    params: &CostParams,
    node: &FilterExpr,
    est: u64,
) -> Result<RowSource> {
    let postings =
        |entry: &SchemaEntry, keys: Vec<Vec<u8>>, include_missing: bool| RowSource::Postings {
            filter: node.orig.clone(),
            attr: entry.id,
            keys,
            include_missing,
            est,
        };
    Ok(match &node.kind {
        ExprKind::Eq { attr, val } => {
            let entry = lookup(ctx.schema, attr)?;
            postings(entry, vec![encode_scalar_attr_key(entry.id, val)?], false)
        }
        ExprKind::In { attr, vals } => {
            let entry = lookup(ctx.schema, attr)?;
            let (keys, has_null) = in_keys(entry, vals)?;
            postings(entry, keys, has_null)
        }
        ExprKind::IsNotNull { attr } => {
            let entry = lookup(ctx.schema, attr)?;
            postings(entry, vec![encode_present_attr_key(entry.id)], false)
        }
        ExprKind::IsNull { attr } => postings(lookup(ctx.schema, attr)?, Vec::new(), true),
        ExprKind::Range { attr, lo, hi } => {
            let range = EncodedRange::new(ctx.schema, attr, lo, hi)?;
            if range.is_empty() {
                return Ok(RowSource::Empty);
            }
            let access = plan_range_access(ctx, params, lookup(ctx.schema, attr)?, &range)?;
            RowSource::Range {
                filter: node.orig.clone(),
                range,
                access,
                est,
            }
        }
        ExprKind::Fts {
            kind,
            attr,
            query,
            last_as_prefix,
        } => RowSource::Fts {
            filter: node.orig.clone(),
            kind: *kind,
            attr: attr.clone(),
            query: query.clone(),
            last_as_prefix: *last_as_prefix,
            est,
        },
        ExprKind::All | ExprKind::Empty | ExprKind::And(_) | ExprKind::Or(_) | ExprKind::Not(_) => {
            unreachable!("not a leaf predicate")
        }
    })
}

/// Zone-prune a range and choose bit-sliced or posting access per segment class.
fn plan_range_access(
    ctx: &PlanContext<'_>,
    params: &CostParams,
    entry: &SchemaEntry,
    range: &EncodedRange,
) -> Result<RangeAccessPlan> {
    let (eligible, checked) = prune_zones(ctx, range)?;
    let pruned = checked - eligible.len() as u32;
    let numeric = matches!(
        entry.attr_type,
        AttributeType::Int | AttributeType::Uint | AttributeType::Float
    );
    let bsi = !eligible.is_empty()
        && entry.storage == ColumnStorage::Inline
        && numeric
        && spans_distinct_values(ctx, range, params.bsi_min_distinct)?;
    let by_class = ctx
        .seg_classes()
        .iter()
        .map(|(_, class, members)| {
            if eligible.is_disjoint(members) {
                RangeAccess::ZonePruned
            } else if bsi && class.sealed {
                RangeAccess::Bsi
            } else {
                RangeAccess::Postings
            }
        })
        .collect();
    Ok(RangeAccessPlan {
        eligible,
        checked,
        pruned,
        by_class,
    })
}

/// Visible segments whose zone map overlaps `range`, and how many were checked.
pub(crate) fn prune_zones(
    ctx: &PlanContext<'_>,
    range: &EncodedRange,
) -> Result<(RoaringBitmap, u32)> {
    let zones = ctx.zones()?.get(&(range.attr, range.tag));
    let mut eligible = RoaringBitmap::new();
    let mut checked = 0;
    for (&seg, entry) in &ctx.snap.segments {
        if !entry.is_visible() {
            continue;
        }
        checked += 1;
        if zones
            .and_then(|m| m.get(&seg))
            .is_some_and(|z| range.overlaps(z))
        {
            eligible.insert(seg);
        }
    }
    Ok((eligible, checked))
}

/// Zone-check counts `(checked, pruned, visited)` for every range under `node`, for query
/// traces of plans that evaluate ranges without reading postings.
pub(crate) fn count_range_zones(
    ctx: &PlanContext<'_>,
    node: &FilterExpr,
    counts: &mut (usize, usize, usize),
) -> Result<()> {
    match &node.kind {
        ExprKind::Range { attr, lo, hi } => {
            let range = EncodedRange::new(ctx.schema, attr, lo, hi)?;
            let (eligible, checked) = prune_zones(ctx, &range)?;
            counts.0 += checked as usize;
            counts.1 += checked as usize - eligible.len() as usize;
            counts.2 += eligible.len() as usize;
        }
        ExprKind::And(children) | ExprKind::Or(children) => {
            for child in children {
                count_range_zones(ctx, child, counts)?;
            }
        }
        ExprKind::Not(child) => count_range_zones(ctx, child, counts)?,
        _ => {}
    }
    Ok(())
}

/// Whether `range` covers at least `min` distinct live values.
fn spans_distinct_values(ctx: &PlanContext<'_>, range: &EncodedRange, min: usize) -> Result<bool> {
    let mut distinct = 0usize;
    ctx.storage.visit_attr_counts(
        range.attr,
        range.tag,
        range.start(),
        |val, _| -> Result<bool> {
            if range.before(val) {
                return Ok(true);
            }
            if range.past(val) {
                return Ok(false);
            }
            distinct += 1;
            Ok(distinct < min)
        },
    )?;
    Ok(distinct >= min)
}
