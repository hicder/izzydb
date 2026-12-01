//! Index-order monotone rank queries.


use izzydb_core::error::Result;
use izzydb_core::rank::{OrderBySpec, RankBy};
use izzydb_core::schema::ScalarValue;
use izzydb_fts::Bm25Result;

use crate::collection::Collection;
use crate::planner::{ExecStats, FilterQuery, PlanContext};
use crate::order_by::OrderPopulation;
use crate::segments::RowResolver;


// ------------------------------------------------------------------------------------------
// Compiled per-row evaluation tree
// ------------------------------------------------------------------------------------------

use super::*;

impl Collection {
    /// Stream `attr` in score order for a monotone rank expression over it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn monotone_rank_query(
        &self,
        ctx: &PlanContext<'_>,
        norm: &RankBy,
        attr: &str,
        descending: bool,
        filter: Option<&FilterQuery>,
        top_k: usize,
        stats: &mut ExecStats,
    ) -> Result<Vec<Bm25Result>> {
        let leaf = match norm {
            RankBy::Product(c) if c.len() == 2 => &c[1],
            leaf => leaf,
        };
        let mut no_lex = Vec::new();
        let node = Node::compile(norm, &self.schema, &mut no_lex);
        let leaf_node = Node::compile(leaf, &self.schema, &mut no_lex);
        let outcome = filter.map(|f| f.execute(ctx, stats)).transpose()?;
        let pop = match outcome {
            None => OrderPopulation::AllLive,
            Some(outcome) => match OrderPopulation::of(outcome) {
                Some(pop) => pop,
                None => return Ok(Vec::new()),
            },
        };

        let spec = if descending {
            OrderBySpec::desc(attr)
        } else {
            OrderBySpec::asc(attr)
        };
        let score_of = |value: &ScalarValue| -> Option<f32> {
            let v = match value {
                ScalarValue::Int(v) => *v as f64,
                ScalarValue::Uint(v) => *v as f64,
                ScalarValue::Float(v) => *v,
                _ => return None,
            };
            Some(eval_value(&node, &leaf_node, v))
        };

        let mut collected: Vec<Bm25Result> = Vec::new();
        let mut boundary: Option<f32> = None;
        self.stream_value_groups(ctx, &spec, pop, &mut |value, group_rows| {
            let Some(score) = score_of(&value) else {
                return Ok(true);
            };
            if score <= 0.0 || score.is_nan() {
                return Ok(false);
            }
            if let Some(b) = boundary
                && score < b
            {
                return Ok(false);
            }
            let doc_ids = RowResolver::resolve_all(&self.storage, &group_rows)?;
            collected.extend(doc_ids.into_iter().map(|id| Bm25Result { id, score }));
            if boundary.is_none() && collected.len() >= top_k {
                boundary = Some(score);
            }
            Ok(true)
        })?;
        sort_results(&mut collected);
        collected.truncate(top_k);
        Ok(collected)
    }
}
