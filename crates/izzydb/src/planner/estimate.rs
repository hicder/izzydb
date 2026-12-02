//! Cardinality estimation from catalog statistics.

use izzydb_core::error::Result;
use izzydb_core::schema::{ColumnStorage, ScalarValue, SchemaEntry};
use izzydb_storage::codec::{encode_present_attr_key, encode_scalar_attr_key};

use super::context::PlanContext;
use super::keys::{EncodedRange, lookup};
use super::logical::{ExprId, ExprKind, FilterExpr};

/// Memoized cardinality estimates for the nodes of one filter.
///
/// Estimates come from live value counts (`0x06`) and FTS document frequencies, so no
/// posting list is loaded. `Eq` and `In` are exact; ranges stop counting once they pass
/// `limit`; `And` takes the smallest child (assuming full correlation); and `Not` is a lower
/// bound, so a zero there does not prove emptiness.
///
/// ```text
/// let mut estimator = Estimator::new(filter.nodes, 65_536);
/// let rows = estimator.estimate(&ctx, &filter.root)?;
/// ```
#[derive(Debug)]
pub(crate) struct Estimator {
    /// Estimate per [`ExprId`], filled on first request.
    memo: Vec<Option<u64>>,
    /// Materialization limit; range counting stops just past it.
    pub limit: u64,
}

impl Estimator {
    /// An estimator for a filter with `nodes` nodes.
    pub(crate) fn new(nodes: ExprId, limit: u64) -> Self {
        Self {
            memo: vec![None; nodes as usize],
            limit,
        }
    }

    /// Estimated live rows matching `node`.
    pub(crate) fn estimate(&mut self, ctx: &PlanContext<'_>, node: &FilterExpr) -> Result<u64> {
        if let Some(est) = self.memo[node.id as usize] {
            return Ok(est);
        }
        let est = self.compute(ctx, node)?;
        self.memo[node.id as usize] = Some(est);
        Ok(est)
    }

    fn compute(&mut self, ctx: &PlanContext<'_>, node: &FilterExpr) -> Result<u64> {
        let live_rows = ctx.live_rows();
        match &node.kind {
            ExprKind::All => Ok(live_rows),
            ExprKind::Empty => Ok(0),
            ExprKind::Fts {
                kind,
                attr,
                query,
                last_as_prefix,
            } => ctx.fts.estimate_fts_predicate(
                ctx.storage,
                ctx.schema,
                *kind,
                attr,
                query,
                *last_as_prefix,
                live_rows,
            ),
            ExprKind::Eq { attr, val } => {
                if matches!(val, ScalarValue::Float(v) if v.is_nan()) {
                    return Ok(0);
                }
                let entry = lookup(ctx.schema, attr)?;
                let key = encode_scalar_attr_key(entry.id, val)?;
                Ok(value_count(ctx, entry, &key)?.min(live_rows))
            }
            ExprKind::In { attr, vals } => {
                let entry = lookup(ctx.schema, attr)?;
                let (keys, has_null) = in_keys(entry, vals)?;
                let mut sum = 0u64;
                for key in keys {
                    sum = sum.saturating_add(value_count(ctx, entry, &key)?);
                }
                if has_null {
                    let present = present_count(ctx, entry)?;
                    sum = sum.saturating_add(live_rows.saturating_sub(present));
                }
                Ok(sum.min(live_rows))
            }
            ExprKind::IsNotNull { attr } => {
                let entry = lookup(ctx.schema, attr)?;
                Ok(present_count(ctx, entry)?.min(live_rows))
            }
            ExprKind::IsNull { attr } => {
                let entry = lookup(ctx.schema, attr)?;
                Ok(live_rows.saturating_sub(present_count(ctx, entry)?))
            }
            ExprKind::Range { attr, lo, hi } => {
                let range = EncodedRange::new(ctx.schema, attr, lo, hi)?;
                if range.is_empty() {
                    return Ok(0);
                }
                let entry = lookup(ctx.schema, attr)?;
                let mut sum = 0u64;
                let cap = self.limit.saturating_add(1);
                let visit = |val: &[u8], cnt: u64| -> Result<bool> {
                    if range.before(val) {
                        return Ok(true);
                    }
                    if range.past(val) {
                        return Ok(false);
                    }
                    sum = sum.saturating_add(cnt);
                    Ok(sum < cap)
                };
                if entry.storage == ColumnStorage::Detached {
                    ctx.storage.visit_detached_counts(
                        range.attr,
                        ctx.detached_gen(range.attr),
                        range.tag,
                        range.start(),
                        visit,
                    )?;
                } else {
                    ctx.storage
                        .visit_attr_counts(range.attr, range.tag, range.start(), visit)?;
                }
                Ok(sum.min(live_rows))
            }
            ExprKind::And(children) => {
                let mut min_est = live_rows;
                for child in children {
                    let est = self.estimate(ctx, child)?;
                    if est == 0 {
                        return Ok(0);
                    }
                    min_est = min_est.min(est);
                }
                Ok(min_est)
            }
            ExprKind::Or(children) => {
                let mut sum = 0u64;
                for child in children {
                    sum = sum.saturating_add(self.estimate(ctx, child)?);
                    if sum >= live_rows {
                        return Ok(live_rows);
                    }
                }
                Ok(sum)
            }
            ExprKind::Not(child) => {
                let inner = self.estimate(ctx, child)?;
                Ok(live_rows.saturating_sub(inner))
            }
        }
    }
}

/// Distinct encoded keys of an `In` list, and whether it also matches missing values.
pub(crate) fn in_keys(entry: &SchemaEntry, vals: &[ScalarValue]) -> Result<(Vec<Vec<u8>>, bool)> {
    let mut has_null = false;
    let mut keys = Vec::with_capacity(vals.len());
    for v in vals {
        match v {
            ScalarValue::Null => has_null = true,
            ScalarValue::Float(f) if f.is_nan() => {}
            _ => keys.push(encode_scalar_attr_key(entry.id, v)?),
        }
    }
    keys.sort_unstable();
    keys.dedup();
    Ok((keys, has_null))
}

/// Live rows holding the value behind `key`.
fn value_count(ctx: &PlanContext<'_>, entry: &SchemaEntry, key: &[u8]) -> Result<u64> {
    if entry.storage == ColumnStorage::Detached {
        ctx.storage
            .get_detached_count(ctx.detached_gen(entry.id), key)
    } else {
        ctx.storage.get_attr_count(key)
    }
}

/// Live rows with any value for `entry`.
fn present_count(ctx: &PlanContext<'_>, entry: &SchemaEntry) -> Result<u64> {
    value_count(ctx, entry, &encode_present_attr_key(entry.id))
}
