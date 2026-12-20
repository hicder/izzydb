//! `GroupBy`: grouped search (result collapsing) and standalone grouped aggregation.
//!
//! * [`Collection::group_by`] is SQL-style `GROUP BY ... AGGREGATE` over a filtered or
//!   unfiltered population (`aggregate`).
//! * [`Collection::search_grouped`], [`Collection::query_grouped`],
//!   [`Collection::hybrid_search_grouped`] and [`Collection::order_by_grouped`] collapse the
//!   ranked hits of an ordinary query into the best `max_groups` groups of `group_size` hits.
//!
//! Every grouped search feeds ranked hits, best first, to a [`collector::GroupCollector`]
//! through a [`GroupFeeder`] that reads group keys in chunks, and stops as soon as the first
//! `max_groups` groups are full. Ordered sources (`ORDER BY`, monotone `RankBy`) are streamed
//! once. Other sources fetch a prefix of the query's ranking and grow it while groups are
//! missing: exact queries (lexical and general `RankBy`) keep doubling until the result is
//! provably complete, so their grouped results are exact; approximate vector and hybrid
//! queries oversample and expand a bounded number of rounds.

mod accum;
mod aggregate;
mod collector;
pub(crate) mod key;
mod order_by;
mod rank;
mod vector;

pub use izzydb_core::group_by::*;

use izzydb_core::config::RowId;
use izzydb_core::error::Result;
use izzydb_core::filter::Filter;
use izzydb_core::schema::ScalarValue;

use crate::attr_reader::ColumnReader;
use crate::collection::Collection;
use crate::planner::{CostParams, ExecStats, FilterQuery, GroupByStrategy, PlanContext};

use aggregate::{MatchedPopulation, attach_aggregates};
use collector::{CollectedGroup, GroupCollector};
use key::{GroupKeyId, KeyEncoder, is_null_keyed, read_columns_any_order};

/// Candidates read per batch while filling the collector, so a query that saturates early
/// reads few group keys.
const KEY_CHUNK: usize = 256;

/// Smallest first candidate prefix of a grouped search.
const MIN_CANDIDATES: usize = 32;

/// One prefix of a query's ranking, as returned by a fetch.
///
/// ```text
/// Fetched { hits: [(row 7, hit), (row 3, hit), ..], exhaustive: false, exact: true }
/// ```
pub(crate) struct Fetched<H> {
    /// Ranked candidates, best first.
    pub hits: Vec<(RowId, H)>,
    /// Whether the query has no candidates beyond these.
    pub exhaustive: bool,
    /// Whether asking for a longer prefix is guaranteed to extend this one, so expansion may
    /// continue until the groups are complete. Approximate queries cap their rounds instead.
    pub exact: bool,
}

impl Collection {
    /// Standalone grouped aggregation (`GROUP BY ... AGGREGATE`) over the documents matching
    /// `filter`, or every live document when `None`.
    ///
    /// Counts over one filterable attribute are answered from global value counts or posting
    /// intersections; every other query hashes the matching rows.
    pub fn group_by(
        &self,
        filter: Option<&Filter>,
        spec: &GroupAggregateSpec,
    ) -> Result<GroupedAggregateResponse> {
        spec.validate(&self.schema)?;
        let ctx = self.plan_context()?;
        let query = filter
            .map(|f| FilterQuery::new(&ctx, CostParams::DEFAULT, f))
            .transpose()?;
        self.group_by_in(&ctx, query.as_ref(), spec, &mut ExecStats::default())
    }
}

/// Candidates of the first prefix: `max_groups * group_size * oversample`, at least `floor`.
pub(crate) fn initial_candidates(spec: &GroupBySpec, oversample: f32, floor: usize) -> usize {
    let want = (spec.max_groups as f64) * (spec.group_size as f64) * f64::from(oversample);
    (want.ceil() as usize).max(floor).max(MIN_CANDIDATES)
}

/// How a prefix-growing grouped search sizes its candidates: the first-round multiplier and
/// the expansion rounds allowed (`None` while the inner query is exact: no cap).
pub(crate) fn growth_for(
    spec: &GroupBySpec,
    params: &CostParams,
    exact: bool,
) -> (f32, Option<usize>) {
    let factor = spec
        .oversample_factor
        .unwrap_or(params.group_oversample_factor);
    (
        factor,
        (!exact).then_some(params.group_max_expansion_rounds),
    )
}

/// The plan-level strategy of a prefix-growing grouped search.
pub(crate) fn strategy_for(
    spec: &GroupBySpec,
    params: &CostParams,
    exact: bool,
) -> GroupByStrategy {
    match growth_for(spec, params, exact) {
        (oversample, None) => GroupByStrategy::Exact { oversample },
        (factor, Some(max_rounds)) => GroupByStrategy::Oversample { factor, max_rounds },
    }
}

/// Fetch candidates in growing prefixes until `spec.max_groups` complete groups are collected
/// or the query is exhausted.
///
/// `fetch(raw_k, round, stats)` returns the best `raw_k` candidates. Each round that does not
/// saturate the collector grows `raw_k` (doubling for exact queries, quadrupling for
/// approximate ones).
pub(crate) fn collect_groups<H: Clone>(
    ctx: &PlanContext<'_>,
    spec: &GroupBySpec,
    growth: (f32, Option<usize>),
    floor: usize,
    stats: &mut ExecStats,
    mut fetch: impl FnMut(usize, usize, &mut ExecStats) -> Result<Fetched<H>>,
) -> Result<Vec<CollectedGroup<H>>> {
    let (oversample, max_rounds) = growth;
    let mut raw_k = initial_candidates(spec, oversample, floor);
    let mut round = 0usize;
    loop {
        let fetched = fetch(raw_k, round, stats)?;
        let collector = fill_collector(ctx, spec, &fetched.hits, stats)?;
        let capped = !fetched.exact && max_rounds.is_some_and(|m| round >= m);
        if collector.is_saturated() || fetched.exhaustive || capped {
            return Ok(collector.finish());
        }
        // Approximate queries have few rounds, so they grow faster to get past a dominant group.
        raw_k = raw_k.saturating_mul(if max_rounds.is_some() { 4 } else { 2 });
        round += 1;
        stats.group_expansion_rounds = round;
    }
}

/// Read the group key of each candidate, in rank order, and collect the groups.
fn fill_collector<H: Clone>(
    ctx: &PlanContext<'_>,
    spec: &GroupBySpec,
    hits: &[(RowId, H)],
    stats: &mut ExecStats,
) -> Result<GroupCollector<H>> {
    let mut feeder = GroupFeeder::new(ctx, spec)?;
    feeder.feed(hits)?;
    stats.group_candidates_scanned = feeder.scanned;
    Ok(feeder.collector)
}

/// Reads group keys for ranked candidates and fills a [`GroupCollector`], stopping early once
/// the result cannot change.
///
/// Candidates arrive in rank order, in any number of calls to [`GroupFeeder::feed`], so a
/// streaming source (such as an `ORDER BY` walk) keeps one feeder for the whole query.
///
/// ```text
/// let mut feeder = GroupFeeder::new(&ctx, &spec)?;     // GROUP BY brand, 3 groups of 2
/// feeder.feed(&[(row7, hit), (row2, hit)])?;    // false: keep going
/// feeder.feed(&[(row9, hit)])?;                        // true: three full groups
/// ```
pub(crate) struct GroupFeeder<'c, H> {
    /// How the spec's null policy treats null-keyed candidates.
    null_policy: GroupNullPolicy,
    /// Attribute ids of the group key, in spec order.
    key_ids: Vec<izzydb_core::config::AttrId>,
    /// Reads key columns for a chunk of rows.
    reader: ColumnReader<'c>,
    /// Maps key tuples to canonical group identities.
    encoder: KeyEncoder,
    /// The groups collected so far.
    pub(crate) collector: GroupCollector<H>,
    /// Rank of the next candidate: its position in the query ranking.
    next_rank: u64,
    /// Candidates offered so far.
    pub(crate) scanned: u64,
}

impl<'c, H: Clone> GroupFeeder<'c, H> {
    /// A feeder for `spec` over the segment snapshot of `ctx`.
    pub(crate) fn new(ctx: &'c PlanContext<'_>, spec: &GroupBySpec) -> Result<Self> {
        let key_ids = spec
            .attrs
            .iter()
            .map(|a| {
                ctx.schema.get_by_name(a).map(|e| e.id).ok_or_else(|| {
                    izzydb_core::error::TreeError::InvalidQuery(format!(
                        "unknown group-by attribute '{a}'"
                    ))
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            null_policy: spec.null_policy,
            key_ids,
            reader: ColumnReader::new(ctx),
            encoder: KeyEncoder::new(ctx.schema, &spec.attrs)?,
            collector: GroupCollector::new(spec.max_groups, spec.group_size),
            next_rank: 0,
            scanned: 0,
        })
    }

    /// Offer the next candidates in rank order, reading their group keys in chunks. Returns
    /// whether the collector is saturated, so the caller can stop producing candidates.
    pub(crate) fn feed(&mut self, hits: &[(RowId, H)]) -> Result<bool> {
        for chunk in hits.chunks(KEY_CHUNK) {
            let rows: Vec<RowId> = chunk.iter().map(|(r, _)| *r).collect();
            let cols = read_columns_any_order(&self.reader, &self.key_ids, &rows)?;
            self.scanned += chunk.len() as u64;
            for (i, (row, hit)) in chunk.iter().enumerate() {
                let rank = self.next_rank;
                self.next_rank += 1;
                let key: Vec<ScalarValue> = cols
                    .iter()
                    .map(|c| c[i].clone().map_or(ScalarValue::Null, key::canonical_value))
                    .collect();
                self.push(key, rank, *row, hit.clone());
            }
            if self.collector.is_saturated() {
                break;
            }
        }
        Ok(self.collector.is_saturated())
    }

    /// Offer one candidate whose canonical key tuple is already known (not read from a column).
    pub(crate) fn feed_keyed(&mut self, key: Vec<ScalarValue>, row: RowId, hit: H) {
        let rank = self.next_rank;
        self.next_rank += 1;
        self.scanned += 1;
        self.push(key, rank, row, hit);
    }

    /// Declare that no later candidate belongs to the group of `key`.
    pub(crate) fn close_group(&mut self, key: &[ScalarValue]) {
        let id = self.encoder.encode(key);
        self.collector.close(&id);
    }

    /// Whether no later candidate can change the result.
    pub(crate) fn is_saturated(&self) -> bool {
        self.collector.is_saturated()
    }

    fn push(&mut self, key: Vec<ScalarValue>, rank: u64, row: RowId, hit: H) {
        let (id, singleton) = match (is_null_keyed(&key), self.null_policy) {
            (true, GroupNullPolicy::Exclude) => return,
            (true, GroupNullPolicy::Singleton) => (GroupKeyId::Singleton(rank), true),
            _ => (self.encoder.encode(&key), false),
        };
        self.collector.push(id, key, singleton, rank, row, hit);
    }
}

/// Build the response from collected groups, attaching aggregations when requested.
pub(crate) fn build_response<H>(
    ctx: &PlanContext<'_>,
    spec: &GroupBySpec,
    groups: Vec<CollectedGroup<H>>,
    population: &MatchedPopulation<'_>,
    stats: &mut ExecStats,
) -> Result<GroupedSearchResponse<H>> {
    let aggregates = attach_aggregates(ctx, spec, &groups, population, stats)?;
    Ok(GroupedSearchResponse {
        groups: groups
            .into_iter()
            .zip(aggregates)
            .map(|(g, aggregates)| SearchGroup {
                key: g.key,
                hits: g.hits,
                aggregates,
            })
            .collect(),
    })
}
