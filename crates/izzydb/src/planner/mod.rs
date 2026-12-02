//! The query planner: turns a request into an inspectable physical plan before any posting,
//! row or vector is read.
//!
//! Planning reads only the catalog: value counts, FTS term statistics, zone maps and segment
//! metadata. Executors (`search`, `facet`, `order_by`, `rank_eval`, and [`crate::filter_plan`]
//! for row sources) run the plan against the same [`PlanContext`] snapshot and make no
//! strategy choices of their own. Where a cardinality estimate is not trustworthy, the plan
//! contains an explicit [`PlanNode::Adaptive`] switch on the actual size.

mod context;
mod cost;
mod estimate;
mod explain;
mod keys;
mod logical;
mod physical;
mod query;
mod rank;
mod rows;
mod stats;
#[cfg(test)]
mod test_hooks;
#[cfg(test)]
mod tests;

pub(crate) use context::{AnnShape, PlanContext};
pub(crate) use cost::CostParams;
pub(crate) use explain::{Renderer, describe_filter, source_label};
pub use explain::{QueryOutput, QueryPlanReport, QueryRequest, QueryTrace};
pub(crate) use keys::EncodedRange;
pub(crate) use physical::*;
pub(crate) use query::{
    FilterQuery, facet_groups, materialize_filter, plan_facet_group, plan_facet_rows,
    plan_group_aggregate, plan_lexical, plan_order, plan_rank, plan_rank_leaf,
    plan_vector,
};
pub(crate) use rank::{RankShape, rank_shape};
pub use stats::{ExecStats, NodeRows};
