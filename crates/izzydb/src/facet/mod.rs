//! Exact faceting engine on v3 segments: adaptive strategy dispatch over live global counts
//! (`default[0x06]`), forward [`AttrReader`] passes (`"docs"`), and inverted per-segment posting
//! intersections (`cf_postings 0x01`). The query planner (`planner`) chooses the strategy per facet group.

mod accum;
mod dispatch;
mod finalize;
mod strat_columnar;
mod strat_global;
mod strat_postings;

use accum::*;
use dispatch::*;
use finalize::*;

pub use izzydb_core::facet::*;
use std::sync::Arc;
use izzydb_core::config::{DocId, RowId};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::filter::Filter;
use izzydb_core::rowset::{Liveness, RowSet};
use crate::planner::{
    CostParams, ExecStats, FilterQuery, PlanContext, facet_groups, plan_facet_group,
    plan_facet_rows,
};

/// Maximum number of rows for the forward `AttrReader` pass to be preferred.
pub const FORWARD_PASS_MAX_DOCS: usize = CostParams::DEFAULT.facet_forward_max;

/// The set of documents facets are computed over.
pub(crate) enum Population<'a> {
    /// Rows matching `filter` (each facet may rewrite it via its `FacetFilterMode`) and, when
    /// `rank_bm` is set, also present in `rank_bm`.
    Query {
        filter: Option<&'a Filter>,
        rank_bm: Option<Arc<RowSet>>,
    },
    /// An explicit live [`RowSet`] (filter modes are ignored).
    RowSet(&'a RowSet),
    /// Explicit `DocId`s (filter modes are ignored; resolved via `default 0x20 id_map`).
    #[allow(dead_code)]
    Docs(&'a [DocId]),
}

/// Compute all `specs` over `pop`. Returns the results and the primary population size.
pub(crate) fn compute_facets(
    env: &PlanContext<'_>,
    specs: &[FacetSpec],
    pop: Population<'_>,
    stats: &mut ExecStats,
) -> Result<(FacetResults, u64)> {
    validate_facet_specs(env.schema, specs)?;
    let mut out: Vec<Option<FacetResult>> = vec![None; specs.len()];

    let total = match pop {
        Population::RowSet(rs) => {
            let idx: Vec<usize> = (0..specs.len()).collect();
            let accs = AttrAccs::build(env, specs, &idx)?;
            let plan = plan_facet_rows(&CostParams::DEFAULT, &Arc::new(rs.clone()));
            exec_group(env, specs, &idx, accs, &plan, None, &mut out, stats)?
        }
        Population::Docs(docs) => {
            let mut ids = docs.to_vec();
            ids.sort_unstable();
            ids.dedup();
            let raw_rows = env.storage.multi_get_id_map(&ids)?;
            let mut rows: Vec<RowId> = raw_rows
                .into_iter()
                .flatten()
                .filter(|&r| env.snap.is_live(r))
                .collect();
            rows.sort_unstable();
            let idx: Vec<usize> = (0..specs.len()).collect();
            let mut accs = AttrAccs::build(env, specs, &idx)?;
            accs.accumulate_rows(env, &rows)?;
            accs.finalize_into(specs, rows.len() as u64, &mut out)?;
            rows.len() as u64
        }
        Population::Query { filter, rank_bm } => {
            let params = CostParams::DEFAULT;
            let mut primary_total = 0;
            for (gi, (group_filter, idxs)) in facet_groups(filter, specs).iter().enumerate() {
                let accs = AttrAccs::build(env, specs, idxs)?;
                let query = group_filter
                    .as_ref()
                    .map(|f| FilterQuery::new(env, params, f))
                    .transpose()?;
                let plan = plan_facet_group(
                    env,
                    &params,
                    query.as_ref(),
                    rank_bm.as_ref(),
                    accs.has_array_ranges(),
                )?;
                let total = exec_group(
                    env,
                    specs,
                    idxs,
                    accs,
                    &plan,
                    query.as_ref(),
                    &mut out,
                    stats,
                )?;
                if gi == 0 {
                    primary_total = total;
                }
            }
            primary_total
        }
    };

    let mut results = FacetResults::default();
    for (spec, res) in specs.iter().zip(out) {
        let res = res.ok_or_else(|| {
            TreeError::InvariantViolation(format!("facet '{}' was not computed", spec.output_name()))
        })?;
        results.facets.insert(spec.output_name().to_owned(), res);
    }
    Ok((results, total))
}

/// Whether a facet group has range facets over array attributes, which rules out deriving
/// its counts from global counts.
pub(crate) fn group_has_array_ranges(
    env: &PlanContext<'_>,
    specs: &[FacetSpec],
    idxs: &[usize],
) -> Result<bool> {
    Ok(AttrAccs::build(env, specs, idxs)?.has_array_ranges())
}

// ---------------------------------------------------------------------------------------------
// Accumulators
// ---------------------------------------------------------------------------------------------
