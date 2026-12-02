//! Grouped `ORDER BY`.

use izzydb_core::error::Result;
use izzydb_core::filter::Filter;
use izzydb_core::rank::{OrderBySpec, OrderedResult, validate_order_by};

use izzydb_core::config::RowId;

use super::aggregate::MatchedPopulation;
use super::{GroupBySpec, GroupFeeder, GroupedSearchResponse, build_response, key};
use crate::collection::Collection;
use crate::order_by::PrimaryKey;
use crate::planner::{CostParams, ExecStats, FilterQuery, PlanContext};

impl Collection {
    /// Attribute-ordered (`ORDER BY`) search collapsed into groups.
    ///
    /// Groups are ordered by their best document under `order_by` (ties by `DocId`). The
    /// result is exact: the ordered stream is read once and stops as soon as `max_groups`
    /// groups hold `group_size` documents each.
    pub fn order_by_grouped(
        &self,
        order_by: &[OrderBySpec],
        filter: Option<&Filter>,
        group_by: &GroupBySpec,
    ) -> Result<GroupedSearchResponse<OrderedResult>> {
        validate_order_by(&self.schema, order_by)?;
        group_by.validate(&self.schema)?;
        let ctx = self.plan_context()?;
        let query = filter
            .map(|f| FilterQuery::new(&ctx, CostParams::DEFAULT, f))
            .transpose()?;
        self.order_by_grouped_in(
            &ctx,
            order_by,
            query.as_ref(),
            group_by,
            &mut ExecStats::default(),
        )
    }

    /// Run a grouped `ORDER BY` against `ctx`. `order_by` and `spec` must be validated.
    ///
    /// Walks the ordered batches once. When the group key is the primary sort key (and the
    /// only group attribute) every value batch is a whole group, so each batch contributes its
    /// best `group_size` rows without reading any group key.
    pub(crate) fn order_by_grouped_in(
        &self,
        ctx: &PlanContext<'_>,
        order_by: &[OrderBySpec],
        filter: Option<&FilterQuery>,
        spec: &GroupBySpec,
        stats: &mut ExecStats,
    ) -> Result<GroupedSearchResponse<OrderedResult>> {
        if spec.max_groups == 0 || self.is_empty() {
            return Ok(GroupedSearchResponse { groups: Vec::new() });
        }
        let aligned = spec.attrs.len() == 1 && spec.attrs[0] == order_by[0].attr;
        stats.group_strategy = Some(if aligned {
            "order_by_aligned"
        } else {
            "order_by_stream"
        });
        let mut feeder = GroupFeeder::new(ctx, spec)?;
        self.walk_ordered(ctx, order_by, filter, stats, &mut |batch| {
            let value = match (&batch.primary, aligned) {
                (PrimaryKey::Value(v), true) => Some(v),
                _ => None,
            };
            let limit = if value.is_some() {
                spec.group_size
            } else {
                usize::MAX
            };
            let rows = self.sort_batch(ctx, order_by, &batch, limit)?;
            if let Some(value) = value {
                // One value is one group: no key reads, and the group is closed afterwards.
                let key = vec![key::canonical_value(value.clone())];
                for r in rows {
                    let row = r.row;
                    feeder.feed_keyed(key.clone(), row, r.into_result());
                }
                feeder.close_group(&key);
            } else {
                let hits: Vec<(RowId, OrderedResult)> =
                    rows.into_iter().map(|r| (r.row, r.into_result())).collect();
                feeder.feed(&hits)?;
            }
            Ok(!feeder.is_saturated())
        })?;
        let population = MatchedPopulation { filter, rank: None };
        stats.group_candidates_scanned = feeder.scanned;
        build_response(ctx, spec, feeder.collector.finish(), &population, stats)
    }
}
