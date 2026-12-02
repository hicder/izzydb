//! `Collection` entry points: rank queries and lexical execution.

use std::sync::Arc;

use izzydb_core::config::{AttrId, RowId};
use izzydb_core::error::Result;
use izzydb_core::filter::Filter;
use izzydb_core::rank::RankBy;
use izzydb_core::rowset::RowSet;
use izzydb_core::schema::{AttributeType, ColumnStorage, ScalarValue};
use izzydb_fts::{Bm25Result, RankModifier};
use izzydb_storage::codec::{RowView, decode_scalar_val_bytes, ordered_type_tag};

use crate::collection::Collection;
use crate::filter_plan::{RowOutcome, materialize};
use crate::fts_index::{LivenessMaskProvider, StorageFtsSource};
use crate::planner::{
    CostParams, ExecStats, FilterQuery, LeafResolution, PlanContext, PlanNode, RankShape,
    materialize_filter, plan_lexical, plan_rank_leaf, rank_shape,
};


// ------------------------------------------------------------------------------------------
// Compiled per-row evaluation tree
// ------------------------------------------------------------------------------------------

use super::*;

impl Collection {
    /// Sound upper bound of a numeric `filterable` attribute using live counts in `default[0x06]`.
    pub(super) fn attr_max_numeric(
        &self,
        ctx: &PlanContext<'_>,
        attr_id: AttrId,
    ) -> Result<Option<f32>> {
        let Some(entry) = self.schema.get_by_id(attr_id) else {
            return Ok(None);
        };
        if !entry.filterable
            || !matches!(
                entry.attr_type,
                AttributeType::Int | AttributeType::Uint | AttributeType::Float
            )
        {
            return Ok(None);
        }
        let tag = ordered_type_tag(entry.attr_type)?;
        let vbytes_opt = if entry.storage == ColumnStorage::Detached {
            let col_gen = ctx.detached_gen(attr_id);
            self.storage.max_detached_count_key(attr_id, col_gen, tag)?
        } else {
            self.storage.max_attr_count_key(attr_id, tag)?
        };
        let Some(vbytes) = vbytes_opt else {
            return Ok(Some(0.0));
        };
        let v = match decode_scalar_val_bytes(tag, &vbytes)? {
            ScalarValue::Int(v) => v as f64,
            ScalarValue::Uint(v) => v as f64,
            ScalarValue::Float(v) => v,
            _ => return Ok(None),
        };
        let ub = round_up_f32(v);
        Ok(ub.is_finite().then_some(ub))
    }

    /// Replace `Filter` leaves with constants or row sets where the plan allows.
    pub(super) fn resolve_filter_sets(&self, ctx: &PlanContext<'_>, node: &mut Node) -> Result<()> {
        match node {
            Node::Filter(f) => {
                let params = CostParams::DEFAULT;
                let query = FilterQuery::new(ctx, params, f)?;
                match plan_rank_leaf(ctx, &params, &query)? {
                    LeafResolution::Const(c) => *node = Node::Const(c),
                    LeafResolution::PerRow => {}
                    LeafResolution::RowSet { max_rows, .. } => {
                        let mut stats = ExecStats::default();
                        match query.execute(ctx, &mut stats)? {
                            RowOutcome::All => *node = Node::Const(1.0),
                            RowOutcome::Empty => *node = Node::Const(0.0),
                            RowOutcome::Rows(rows) if rows.len() <= max_rows => {
                                *node = Node::RowSet(Arc::new(rows.clone()));
                            }
                            RowOutcome::Rows(_) | RowOutcome::Lazy { .. } => {}
                        }
                    }
                }
            }
            Node::Sum(c) | Node::Max(c) | Node::Product(c) => {
                for n in c {
                    self.resolve_filter_sets(ctx, n)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Execute any validated [`RankBy`] with an optional filter; exact top-k by
    /// `score DESC, DocId ASC`.
    pub(crate) fn rank_query(
        &self,
        rank_by: &RankBy,
        filter: Option<&Filter>,
        top_k: usize,
    ) -> Result<Vec<Bm25Result>> {
        rank_by.validate(&self.schema)?;
        let ctx = self.plan_context()?;
        let query = filter
            .map(|f| FilterQuery::new(&ctx, CostParams::DEFAULT, f))
            .transpose()?;
        self.rank_query_in(
            &ctx,
            rank_by,
            query.as_ref(),
            top_k,
            &mut ExecStats::default(),
        )
    }

    /// Run a rank query against `ctx`. `rank_by` must be validated.
    pub(crate) fn rank_query_in(
        &self,
        ctx: &PlanContext<'_>,
        rank_by: &RankBy,
        filter: Option<&FilterQuery>,
        top_k: usize,
        stats: &mut ExecStats,
    ) -> Result<Vec<Bm25Result>> {
        Ok(self
            .rank_rows_in(ctx, rank_by, filter, top_k, stats)?
            .into_iter()
            .map(|(_, hit)| hit)
            .collect())
    }

    /// [`Collection::rank_query_in`] returning each hit's row with it.
    pub(crate) fn rank_rows_in(
        &self,
        ctx: &PlanContext<'_>,
        rank_by: &RankBy,
        filter: Option<&FilterQuery>,
        top_k: usize,
        stats: &mut ExecStats,
    ) -> Result<Vec<RankedRow>> {
        if top_k == 0 || self.is_empty() {
            return Ok(Vec::new());
        }
        let norm = rank_by.normalize();
        if matches!(norm, RankBy::Const(c) if c <= 0.0) {
            return Ok(Vec::new());
        }
        match rank_shape(&self.schema, &norm) {
            RankShape::Lexical => self.lexical_query(ctx, &norm, filter, top_k, None, stats),
            RankShape::Rescored { lex, mult, add } => {
                self.rescored_query(ctx, &norm, lex, mult, add, filter, top_k, stats)
            }
            RankShape::Monotone { attr, descending } => {
                self.monotone_rank_query(ctx, &norm, &attr, descending, filter, top_k, stats)
            }
            RankShape::General => {
                let mut topk = TopK::new(top_k);
                self.general_eval(ctx, &norm, filter, stats, &mut |row, doc_id, s| {
                    topk.push(row, doc_id, s)
                })?;
                Ok(topk.into_sorted())
            }
        }
    }

    /// Exact [`RowSet`] of all live rows with score `> 0` (used for faceting).
    pub(crate) fn rank_matching_rowset(
        &self,
        ctx: &PlanContext<'_>,
        rank_by: &RankBy,
    ) -> Result<RowSet> {
        rank_by.validate(&self.schema)?;
        if self.is_empty() {
            return Ok(RowSet::empty());
        }
        let norm = rank_by.normalize();
        if norm.is_pure_lexical() {
            return self.fts_index.eval_rank_by_match_rowset_at(
                &self.storage,
                &ctx.snap,
                &self.schema,
                &norm,
            );
        }
        let mut rows = Vec::new();
        let mut stats = ExecStats::default();
        self.general_eval(ctx, &norm, None, &mut stats, &mut |row, _doc_id, _s| {
            rows.push(row)
        })?;
        Ok(RowSet::from_rows(rows))
    }

    /// Run a pure lexical `rank_by` through MAXSCORE using the planned row mask and
    /// post-filter, with an optional [`LexModifier`].
    pub(crate) fn lexical_query(
        &self,
        ctx: &PlanContext<'_>,
        rank_by: &RankBy,
        filter: Option<&FilterQuery>,
        top_k: usize,
        modifier: Option<&LexModifier>,
        stats: &mut ExecStats,
    ) -> Result<Vec<RankedRow>> {
        match plan_lexical(ctx, filter)? {
            PlanNode::Empty => return Ok(Vec::new()),
            PlanNode::Lexical {
                mask: None,
                post_filter: None,
            } => return self.run_lexical(ctx, rank_by, top_k, None, None, modifier),
            _ => {}
        }
        let Some(filter) = filter else {
            return self.run_lexical(ctx, rank_by, top_k, None, None, modifier);
        };
        // The plan's mask and post-filter are the filter's own rows and residual.
        match filter.execute(ctx, stats)? {
            RowOutcome::Empty => Ok(Vec::new()),
            RowOutcome::All => self.run_lexical(ctx, rank_by, top_k, None, None, modifier),
            RowOutcome::Rows(rows) => {
                self.run_lexical(ctx, rank_by, top_k, Some(rows), None, modifier)
            }
            RowOutcome::Lazy { residual, seed, .. } => self.run_lexical(
                ctx,
                rank_by,
                top_k,
                seed.as_ref(),
                Some(&residual.filter),
                modifier,
            ),
        }
    }

    pub(super) fn run_lexical(
        &self,
        ctx: &PlanContext<'_>,
        rank_by: &RankBy,
        top_k: usize,
        filter_rs: Option<&RowSet>,
        post_filter: Option<&Filter>,
        modifier: Option<&LexModifier>,
    ) -> Result<Vec<RankedRow>> {
        let mask = LivenessMaskProvider {
            snap: &ctx.snap,
            filter: filter_rs,
        };
        let source = StorageFtsSource::new(&self.storage).with_snapshot(&ctx.snap);
        let Some(m) = modifier else {
            return match post_filter {
                None => self.fts_index.query_bm25_rows_from(
                    &source,
                    &self.schema,
                    rank_by,
                    top_k,
                    Some(&mask),
                    None,
                    None,
                ),
                Some(f) => {
                    let mut lazy = |row: RowId| -> Result<bool> {
                        let Some(slice) = self.storage.get_row_bytes_pinned(row)? else {
                            return Ok(false);
                        };
                        let view = RowView::parse(&slice)?;
                        RowCtx::new(self, row, view).filter_matches(f)
                    };
                    self.fts_index.query_bm25_rows_from(
                        &source,
                        &self.schema,
                        rank_by,
                        top_k,
                        Some(&mask),
                        Some(&mut lazy),
                        None,
                    )
                }
            };
        };

        let mut rescore = |row: RowId, s_ub: f32| -> Result<f32> {
            let Some(slice) = self.storage.get_row_bytes_pinned(row)? else {
                return Ok(0.0);
            };
            let view = RowView::parse(&slice)?;
            let ctx = RowCtx::new(self, row, view);
            if let Some(f) = post_filter
                && !ctx.filter_matches(f)?
            {
                return Ok(0.0);
            }
            let mv = match &m.mult {
                Some(n) => n.eval(&ctx, &[])?,
                None => m.mult_ub,
            };
            let av = match &m.add {
                Some(n) => n.eval(&ctx, &[])?,
                None => 0.0,
            };
            let lexical = if mv == m.mult_ub {
                s_ub
            } else {
                s_ub * (mv / m.mult_ub)
            };
            let total = lexical + av;
            Ok(if total.is_nan() {
                0.0
            } else {
                total.min(f32::MAX)
            })
        };
        self.fts_index.query_bm25_rows_from(
            &source,
            &self.schema,
            rank_by,
            top_k,
            Some(&mask),
            None,
            Some(RankModifier {
                mult_ub: m.mult_ub,
                add_ub: m.add_ub,
                rescore: &mut rescore,
            }),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn rescored_query(
        &self,
        ctx: &PlanContext<'_>,
        norm: &RankBy,
        lex: RankBy,
        mult: Vec<RankBy>,
        add: Vec<RankBy>,
        filter: Option<&FilterQuery>,
        top_k: usize,
        stats: &mut ExecStats,
    ) -> Result<Vec<RankedRow>> {
        let mut no_lex = Vec::new();
        let mut mult_node = (!mult.is_empty())
            .then(|| Node::compile(&RankBy::Product(mult).normalize(), &self.schema, &mut no_lex));
        let add_expr = (!add.is_empty()).then(|| RankBy::Sum(add).normalize());
        let mut add_node = add_expr
            .as_ref()
            .map(|e| Node::compile(e, &self.schema, &mut no_lex));
        if let Some(n) = mult_node.as_mut() {
            self.resolve_filter_sets(ctx, n)?;
        }
        if let Some(n) = add_node.as_mut() {
            self.resolve_filter_sets(ctx, n)?;
        }
        let mult_ub = match &mult_node {
            Some(n) => n.upper_bound(self, ctx)?,
            None => 1.0,
        };
        let add_ub = match &add_node {
            Some(n) => n.upper_bound(self, ctx)?,
            None => 0.0,
        };
        if !(mult_ub.is_finite() && mult_ub > 0.0 && add_ub.is_finite()) {
            let mut topk = TopK::new(top_k);
            self.general_eval(ctx, norm, filter, stats, &mut |row, doc_id, s| {
                topk.push(row, doc_id, s)
            })?;
            return Ok(topk.into_sorted());
        }
        let modifier = LexModifier {
            mult: mult_node,
            add: add_node,
            mult_ub,
            add_ub,
        };
        let mut results =
            self.lexical_query(ctx, &lex, filter, top_k, Some(&modifier), stats)?;

        if let Some(add_node) = modifier.add.as_ref()
            && add_ub > 0.0
        {
            let covered =
                results.len() == top_k && results.last().is_some_and(|r| r.1.score > add_ub);
            if !covered {
                let lex_rs = self.fts_index.eval_rank_by_match_rowset_at(
                    &self.storage,
                    &ctx.snap,
                    &self.schema,
                    &lex,
                )?;
                let support = add_expr.as_ref().and_then(positive_support);
                let cand_rs = match (support, filter) {
                    (Some(sup), Some(f)) => materialize_filter(
                        ctx,
                        &Filter::And(vec![f.filter().clone(), sup]),
                    )?,
                    (Some(sup), None) => materialize_filter(ctx, &sup)?,
                    (None, Some(f)) => materialize(ctx, f.execute(ctx, stats)?)?.into_owned(),
                    (None, None) => RowSet::from_all_live(&*ctx.snap),
                }
                .and_not(&lex_rs);

                let mut topk = TopK::new(top_k);
                self.scan_rowset(ctx, add_node, &cand_rs, &[], &mut |row, doc_id, s| {
                    topk.push(row, doc_id, s)
                })?;
                results.extend(topk.into_sorted());
                sort_results(&mut results);
                results.truncate(top_k);
            }
        }
        Ok(results)
    }
}
