//! Execution of [`PlanNode::Adaptive`] switch points.

use std::borrow::Cow;

use izzydb_core::error::{Result, TreeError};
use izzydb_core::rowset::RowSet;

use super::exec::{RowOutcome, exec_row_source, into_rows};
use crate::planner::{ExecStats, FilterQuery, PlanContext, PlanNode, RowSource};

/// The plan an adaptive node settled on, with the rows produced on the way there.
///
/// ```text
/// let chosen = resolve_adaptive(&ctx, &plan, Some(&filter), &mut stats, |_| true)?;
/// if let PlanNode::Vector(VectorPlan::ExactScan { population }) = chosen.node {
///     let rows = chosen.rows(&ctx, population, Some(&filter), &mut stats)?;
/// }
/// ```
pub(crate) struct Resolved<'p, 'f> {
    /// The first node on the chosen path that is not adaptive.
    pub node: &'p PlanNode,
    /// What [`RowSource::Input`] refers to inside `node`; `None` if `node` was never adaptive.
    pub input: Option<Cow<'f, RowOutcome>>,
}

/// Follow adaptive nodes by producing their sources and matching arm rules against the actual
/// size. `accept` lets the caller decline an arm whose resources turn out to be missing.
pub(crate) fn resolve_adaptive<'p, 'f>(
    ctx: &PlanContext<'_>,
    mut node: &'p PlanNode,
    filter: Option<&'f FilterQuery>,
    stats: &mut ExecStats,
    mut accept: impl FnMut(&PlanNode) -> bool,
) -> Result<Resolved<'p, 'f>> {
    const EMPTY: &PlanNode = &PlanNode::Empty;
    let mut input: Option<Cow<'f, RowOutcome>> = None;
    while let PlanNode::Adaptive {
        source,
        arms,
        otherwise,
        on_all,
        on_empty,
    } = node
    {
        let mut outcome = produce(ctx, source, input.take(), filter, stats)?;
        node = match (&*outcome, on_all) {
            (RowOutcome::Empty, _) => on_empty.as_deref().unwrap_or(EMPTY),
            (RowOutcome::All, Some(on_all)) => on_all,
            _ => {
                if matches!(*outcome, RowOutcome::All) {
                    let all = RowSet::from_all_live(&*ctx.snap);
                    outcome = Cow::Owned(RowOutcome::Rows(all));
                }
                outcome
                    .rows()
                    .map(RowSet::len)
                    .and_then(|len| {
                        arms.iter()
                            .find(|arm| arm.rule.matches(len) && accept(&arm.plan))
                    })
                    .map_or(&**otherwise, |arm| &arm.plan)
            }
        };
        input = Some(outcome);
    }
    Ok(Resolved { node, input })
}

/// Produce the outcome of a plan node's source.
///
/// `input` is consumed by [`RowSource::Input`]; the query's own filter comes from `filter`'s
/// memo so it is never executed twice.
pub(crate) fn produce<'f>(
    ctx: &PlanContext<'_>,
    source: &RowSource,
    input: Option<Cow<'f, RowOutcome>>,
    filter: Option<&'f FilterQuery>,
    stats: &mut ExecStats,
) -> Result<Cow<'f, RowOutcome>> {
    Ok(match source {
        RowSource::Input => input.ok_or_else(|| {
            TreeError::InvariantViolation("plan input used outside an adaptive node".into())
        })?,
        RowSource::Filter(_) if filter.is_some() => match filter {
            Some(query) => Cow::Borrowed(query.execute(ctx, stats)?),
            None => unreachable!("guarded by is_some"),
        },
        RowSource::Materialize(inner) => {
            let outcome = produce(ctx, inner, input, filter, stats)?.into_owned();
            let rows = into_rows(ctx, outcome)?;
            Cow::Owned(if rows.is_empty() {
                RowOutcome::Empty
            } else {
                RowOutcome::Rows(rows)
            })
        }
        other => Cow::Owned(exec_row_source(ctx, other, stats)?),
    })
}
