//! Execution of planned facet groups.

use izzydb_core::config::RowId;
use izzydb_core::error::{Result, TreeError};
use izzydb_core::rowset::RowSet;

use crate::filter_plan::{Resolved, materialize, produce, resolve_adaptive};
use crate::planner::{ExecStats, FacetGroupPlan, FilterQuery, PlanNode, RowSource};

use super::*;

/// Run one facet group's plan and return the group's population size.
#[allow(clippy::too_many_arguments)]
pub(super) fn exec_group(
    env: &PlanContext<'_>,
    specs: &[FacetSpec],
    idxs: &[usize],
    mut accs: AttrAccs,
    plan: &PlanNode,
    filter: Option<&FilterQuery>,
    out: &mut [Option<FacetResult>],
    stats: &mut ExecStats,
) -> Result<u64> {
    let Resolved { node, input } = resolve_adaptive(env, plan, filter, stats, |_| true)?;
    let group = match node {
        PlanNode::Empty => {
            accs.finalize_into(specs, 0, out)?;
            return Ok(0);
        }
        PlanNode::FacetGroup(group) => group,
        other => {
            return Err(TreeError::InvariantViolation(format!(
                "facet group cannot run plan {other:?}"
            )));
        }
    };
    stats.facet_strategies.push(group.name());
    let population = |source: &RowSource, stats: &mut ExecStats| -> Result<RowSet> {
        let outcome = produce(env, source, input, filter, stats)?;
        Ok(materialize(env, &outcome)?.into_owned())
    };
    let total = match group {
        FacetGroupPlan::Global => {
            accs.load_global_counts(env)?;
            env.live_rows()
        }
        FacetGroupPlan::ForwardDocs { population: source } => {
            let rows: Vec<RowId> = population(source, stats)?.iter().collect();
            accs.accumulate_rows(env, &rows)?;
            rows.len() as u64
        }
        FacetGroupPlan::Complement { inner } => {
            let excluded: Vec<RowId> = population(inner, stats)?.iter().collect();
            let mut inner_accs = AttrAccs::build(env, specs, idxs)?;
            inner_accs.accumulate_rows(env, &excluded)?;
            accs.load_global_counts(env)?;
            accs.subtract(&inner_accs)?;
            env.live_rows().saturating_sub(excluded.len() as u64)
        }
        FacetGroupPlan::PostingIntersect { population: source, .. } => {
            let rows = population(source, stats)?;
            accs.accumulate_rowset_postings(env, &rows)?;
            rows.len()
        }
    };
    accs.finalize_into(specs, total, out)?;
    Ok(total)
}

impl AttrAccs {
    /// Remove the counts of an excluded subset from global counts.
    fn subtract(&mut self, excluded: &AttrAccs) -> Result<()> {
        for (acc, sub) in self.accs.iter_mut().zip(&excluded.accs) {
            for (k, &c) in &sub.values {
                let slot = acc.values.get_mut(k.as_slice()).ok_or_else(|| {
                    TreeError::InvariantViolation(format!(
                        "complement facet: value {k:?} missing from global counts"
                    ))
                })?;
                *slot = slot.checked_sub(c).ok_or_else(|| {
                    TreeError::InvariantViolation(
                        "complement facet: inner count exceeds global count".into(),
                    )
                })?;
            }
            if acc.need_present {
                acc.present = acc.present.checked_sub(sub.present).ok_or_else(|| {
                    TreeError::InvariantViolation(
                        "complement facet: inner presence exceeds global presence".into(),
                    )
                })?;
            }
        }
        Ok(())
    }
}
