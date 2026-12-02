//! Grouped lexical / `RankBy` search.

use izzydb_core::error::Result;
use izzydb_core::filter::Filter;
use izzydb_core::rank::RankBy;
use izzydb_fts::Bm25Result;

use super::aggregate::MatchedPopulation;
use super::{
    Fetched, GroupBySpec, GroupFeeder, GroupedSearchResponse, build_response, collect_groups,
    growth_for,
};
use crate::collection::Collection;
use crate::planner::{CostParams, ExecStats, FilterQuery, PlanContext, RankShape, rank_shape};

/// Hits a general (row-scanning) rank query keeps on its first pass. Every pass scores every
/// candidate row, so a large first prefix avoids re-scanning, and the ranking heap stays small.
const GENERAL_FIRST_PASS: usize = 1 << 14;

impl Collection {
    /// Lexical / `RankBy` search collapsed into groups.
    ///
    /// Groups are ordered by their best hit (`score DESC, DocId ASC`). Every `RankBy` shape is
    /// exact: the ranked prefix grows until `max_groups` groups hold `group_size` hits each,
    /// or every document scoring above zero has been read.
    pub fn query_grouped(
        &self,
        rank_by: &RankBy,
        filter: Option<&Filter>,
        group_by: &GroupBySpec,
    ) -> Result<GroupedSearchResponse<Bm25Result>> {
        rank_by.validate(&self.schema)?;
        group_by.validate(&self.schema)?;
        let ctx = self.plan_context()?;
        let query = filter
            .map(|f| FilterQuery::new(&ctx, CostParams::DEFAULT, f))
            .transpose()?;
        self.query_grouped_in(
            &ctx,
            rank_by,
            query.as_ref(),
            group_by,
            &mut ExecStats::default(),
        )
    }

    /// Alias of [`Collection::query_grouped`].
    pub fn query_bm25_grouped(
        &self,
        rank_by: &RankBy,
        filter: Option<&Filter>,
        group_by: &GroupBySpec,
    ) -> Result<GroupedSearchResponse<Bm25Result>> {
        self.query_grouped(rank_by, filter, group_by)
    }

    /// Run a grouped rank query against `ctx`. `rank_by` and `spec` must be validated.
    ///
    /// Each [`RankShape`] gets its own exact strategy:
    ///
    /// * `Monotone` streams the attribute index in score order into the collector and stops
    ///   the moment the groups are complete (`rank_stream`).
    /// * `General` scores every candidate row on each pass, so its first pass keeps
    ///   [`GENERAL_FIRST_PASS`] hits and rarely needs a second (`rank_scan`).
    /// * `Lexical` and `Rescored` run MAXSCORE for a prefix of `raw_k` hits and double it until
    ///   complete (`rank_prefix`); hits carry their rows, so no document lookup is needed.
    pub(crate) fn query_grouped_in(
        &self,
        ctx: &PlanContext<'_>,
        rank_by: &RankBy,
        filter: Option<&FilterQuery>,
        spec: &GroupBySpec,
        stats: &mut ExecStats,
    ) -> Result<GroupedSearchResponse<Bm25Result>> {
        if spec.max_groups == 0 || self.is_empty() {
            return Ok(GroupedSearchResponse { groups: Vec::new() });
        }
        let norm = rank_by.normalize();
        let groups = if matches!(norm, RankBy::Const(c) if c <= 0.0) {
            Vec::new()
        } else {
            match rank_shape(&self.schema, &norm) {
                RankShape::Monotone { attr, descending } => {
                    stats.group_strategy = Some("rank_stream");
                    let mut feeder = GroupFeeder::new(ctx, spec)?;
                    self.monotone_batches(
                        ctx,
                        &norm,
                        &attr,
                        descending,
                        filter,
                        stats,
                        &mut |batch| {
                            feeder.feed(&batch)?;
                            Ok(!feeder.is_saturated())
                        },
                    )?;
                    stats.group_candidates_scanned = feeder.scanned;
                    feeder.collector.finish()
                }
                shape => {
                    let (name, floor) = match shape {
                        RankShape::General => ("rank_scan", GENERAL_FIRST_PASS),
                        _ => ("rank_prefix", 0),
                    };
                    stats.group_strategy = Some(name);
                    let growth = growth_for(spec, &CostParams::DEFAULT, true);
                    let live = ctx.live_rows();
                    collect_groups(ctx, spec, growth, floor, stats, |raw_k, _, stats| {
                        let hits = self.rank_rows_in(ctx, rank_by, filter, raw_k, stats)?;
                        let exhaustive = hits.len() < raw_k || raw_k as u64 >= live;
                        Ok(Fetched {
                            hits,
                            exhaustive,
                            exact: true,
                        })
                    })?
                }
            }
        };
        let rank = || self.rank_matching_rowset(ctx, rank_by);
        let population = MatchedPopulation {
            filter,
            rank: Some(&rank),
        };
        build_response(ctx, spec, groups, &population, stats)
    }
}
