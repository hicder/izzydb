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
    ) -> Result<Vec<RankedRow>> {
        let mut collected: Vec<RankedRow> = Vec::new();
        self.monotone_batches(ctx, norm, attr, descending, filter, stats, &mut |batch| {
            collected.extend(batch);
            Ok(collected.len() < top_k)
        })?;
        collected.truncate(top_k);
        Ok(collected)
    }

    /// Stream a monotone rank expression over `attr` as batches of equal score, best first.
    ///
    /// Each batch holds every matching document with one score, sorted by `DocId`, so the
    /// batches concatenate into the exact ranking (`score DESC, DocId ASC`) even when different
    /// attribute values tie on score. `f` returns `false` to stop reading the index.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn monotone_batches(
        &self,
        ctx: &PlanContext<'_>,
        norm: &RankBy,
        attr: &str,
        descending: bool,
        filter: Option<&FilterQuery>,
        stats: &mut ExecStats,
        f: &mut dyn FnMut(Vec<RankedRow>) -> Result<bool>,
    ) -> Result<()> {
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
                None => return Ok(()),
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

        let flush = |mut batch: Vec<RankedRow>,
                     f: &mut dyn FnMut(Vec<RankedRow>) -> Result<bool>|
         -> Result<bool> {
            batch.sort_unstable_by_key(|(_, hit)| hit.id);
            f(batch)
        };
        // Value groups with the same score are merged before they are emitted.
        let mut pending: Option<(f32, Vec<RankedRow>)> = None;
        let mut stopped = false;
        self.stream_value_groups(ctx, &spec, pop, &mut |value, group_rows| {
            let Some(score) = score_of(&value) else {
                return Ok(true);
            };
            if score <= 0.0 || score.is_nan() {
                return Ok(false);
            }
            let doc_ids = RowResolver::resolve_all(&self.storage, &group_rows)?;
            let rows = group_rows
                .into_iter()
                .zip(doc_ids)
                .map(|(row, id)| (row, Bm25Result { id, score }));
            match &mut pending {
                Some((pending_score, batch)) if *pending_score == score => batch.extend(rows),
                _ => {
                    if let Some((_, batch)) = pending.take()
                        && !flush(batch, f)?
                    {
                        stopped = true;
                        return Ok(false);
                    }
                    pending = Some((score, rows.collect()));
                }
            }
            Ok(true)
        })?;
        if !stopped && let Some((_, batch)) = pending.take() {
            flush(batch, f)?;
        }
        Ok(())
    }
}
