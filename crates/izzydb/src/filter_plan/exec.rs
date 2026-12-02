//! Row-source execution: runs planned [`RowSource`]s against the plan's snapshot.

use std::borrow::Cow;

use izzydb_core::config::{RowId, SegmentId};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::rowset::{Liveness, RowSet};
use izzydb_storage::codec::{RowView, SEG_FLAG_HAS_COLUMNS, SegmentState};
use roaring::RoaringBitmap;

use super::columnar::{CompiledColumnFilter, eval_column_filter_segment};
use super::postings::{load_postings_for_keys, load_postings_range};
use crate::detached::filter_rows_mixed_batch;
use crate::planner::{ExecStats, NodeRows, PlanContext, ResidualEval, ResidualPlan, RowSource};

const ROW_BATCH: usize = 1024;

/// What a [`RowSource`] produced.
///
/// `All` and `Empty` are kept apart from `Rows` because query plans treat "every live row"
/// differently from a materialized set of the same rows. A `Lazy` outcome still has its
/// residual to apply, which vector search, ranking and `ORDER BY` do incrementally.
///
/// ```text
/// RowOutcome::Lazy { residual, seed: Some(rows_of_tenant_7), estimate: 412 }
/// ```
#[derive(Debug, Clone)]
pub(crate) enum RowOutcome {
    /// Every live row.
    All,
    /// No rows.
    Empty,
    /// A non-empty exact set of live rows.
    Rows(RowSet),
    /// Rows of `seed` (every live row when `None`) that pass `residual`.
    Lazy {
        residual: ResidualPlan,
        seed: Option<RowSet>,
        /// The planned estimate, tightened by the size of `seed`.
        estimate: u64,
    },
}

impl RowOutcome {
    fn of(rows: RowSet) -> Self {
        if rows.is_empty() {
            Self::Empty
        } else {
            Self::Rows(rows)
        }
    }

    /// Rows already materialized: the set itself, or a lazy outcome's seed.
    pub(crate) fn rows(&self) -> Option<&RowSet> {
        match self {
            Self::Rows(rows) => Some(rows),
            Self::Lazy { seed, .. } => seed.as_ref(),
            Self::All | Self::Empty => None,
        }
    }
}

/// Apply any residual and return the exact live rows of `outcome`.
pub(crate) fn materialize<'o>(
    ctx: &PlanContext<'_>,
    outcome: &'o RowOutcome,
) -> Result<Cow<'o, RowSet>> {
    Ok(match outcome {
        RowOutcome::All => Cow::Owned(RowSet::from_all_live(&*ctx.snap)),
        RowOutcome::Empty => Cow::Owned(RowSet::empty()),
        RowOutcome::Rows(rows) => Cow::Borrowed(rows),
        RowOutcome::Lazy { residual, seed, .. } => {
            Cow::Owned(materialize_residual(ctx, residual, seed.as_ref())?)
        }
    })
}

/// [`materialize`] for an owned outcome.
pub(crate) fn into_rows(ctx: &PlanContext<'_>, outcome: RowOutcome) -> Result<RowSet> {
    match outcome {
        RowOutcome::Rows(rows) => Ok(rows),
        other => Ok(materialize(ctx, &other)?.into_owned()),
    }
}

/// Run a planned source.
///
/// `Input` is only meaningful inside an adaptive node, which resolves it before calling this.
pub(crate) fn exec_row_source(
    ctx: &PlanContext<'_>,
    source: &RowSource,
    stats: &mut ExecStats,
) -> Result<RowOutcome> {
    let outcome = match source {
        RowSource::AllLive => RowOutcome::All,
        RowSource::Empty => RowOutcome::Empty,
        RowSource::Postings {
            attr,
            keys,
            include_missing,
            ..
        } => {
            let entry = ctx.schema.get_by_id(*attr).ok_or_else(|| {
                TreeError::InvariantViolation(format!("planned attribute {attr} is not in schema"))
            })?;
            let mut rows = load_postings_for_keys(ctx, entry, keys)?;
            if *include_missing {
                let present = load_postings_for_keys(
                    ctx,
                    entry,
                    &[izzydb_storage::codec::encode_present_attr_key(entry.id)],
                )?;
                let missing = RowSet::from_all_live(&*ctx.snap).and_not(&present);
                rows = rows.or(&missing);
            }
            RowOutcome::of(rows)
        }
        RowSource::Range { range, access, .. } => {
            RowOutcome::of(load_postings_range(ctx, range, access, stats)?)
        }
        RowSource::Fts {
            kind,
            attr,
            query,
            last_as_prefix,
            ..
        } => RowOutcome::of(ctx.fts.eval_fts_predicate_at(
            ctx.storage,
            &ctx.snap,
            ctx.schema,
            *kind,
            attr,
            query,
            *last_as_prefix,
        )?),
        RowSource::Intersect { children, .. } => {
            let mut acc: Option<RowSet> = None;
            let mut empty = false;
            for child in children {
                let rows = match exec_row_source(ctx, child, stats)? {
                    RowOutcome::All => continue,
                    other => into_rows(ctx, other)?,
                };
                let next = match acc.take() {
                    Some(prev) => prev.and(&rows),
                    None => rows,
                };
                if next.is_empty() {
                    empty = true;
                    break;
                }
                acc = Some(next);
            }
            match acc {
                _ if empty => RowOutcome::Empty,
                Some(rows) => RowOutcome::Rows(rows),
                None => RowOutcome::All,
            }
        }
        RowSource::Union { children, .. } => {
            let mut acc = RowSet::empty();
            let mut all = false;
            for child in children {
                match exec_row_source(ctx, child, stats)? {
                    RowOutcome::All => {
                        all = true;
                        break;
                    }
                    RowOutcome::Empty => {}
                    other => acc = acc.or(&into_rows(ctx, other)?),
                }
            }
            if all {
                RowOutcome::All
            } else {
                RowOutcome::of(acc)
            }
        }
        RowSource::Complement { inner, .. } => match exec_row_source(ctx, inner, stats)? {
            RowOutcome::All => RowOutcome::Empty,
            RowOutcome::Empty => RowOutcome::All,
            other => {
                let rows = into_rows(ctx, other)?;
                RowOutcome::of(RowSet::from_all_live(&*ctx.snap).and_not(&rows))
            }
        },
        RowSource::Residual {
            input,
            residual,
            est,
            ..
        } => match exec_row_source(ctx, input, stats)? {
            RowOutcome::Empty => RowOutcome::Empty,
            RowOutcome::All => RowOutcome::Lazy {
                residual: residual.clone(),
                seed: None,
                estimate: *est,
            },
            other => {
                let seed = into_rows(ctx, other)?;
                RowOutcome::Lazy {
                    residual: residual.clone(),
                    estimate: seed.len().min(*est),
                    seed: Some(seed),
                }
            }
        },
        RowSource::Filter(inner) => return exec_row_source(ctx, inner, stats),
        RowSource::Materialize(inner) => {
            let outcome = exec_row_source(ctx, inner, stats)?;
            RowOutcome::of(into_rows(ctx, outcome)?)
        }
        RowSource::Given { rows, .. } => RowOutcome::of((**rows).clone()),
        RowSource::Input => {
            return Err(TreeError::InvariantViolation(
                "plan input used outside an adaptive node".into(),
            ));
        }
    };
    if stats.detailed {
        record_node(ctx, source, &outcome, stats);
    }
    Ok(outcome)
}

fn record_node(
    ctx: &PlanContext<'_>,
    source: &RowSource,
    outcome: &RowOutcome,
    stats: &mut ExecStats,
) {
    let Some((node, estimated)) = crate::planner::source_label(source) else {
        return;
    };
    let actual = match outcome {
        RowOutcome::All => ctx.live_rows(),
        RowOutcome::Lazy { seed: None, .. } => ctx.live_rows(),
        other => other.rows().map_or(0, RowSet::len),
    };
    stats.nodes.push(NodeRows {
        node,
        estimated,
        actual,
    });
}

/// Evaluate `residual` over `seed` (every live row when `None`), using the evaluator the plan
/// chose for each segment's class.
pub(crate) fn materialize_residual(
    ctx: &PlanContext<'_>,
    residual: &ResidualPlan,
    seed: Option<&RowSet>,
) -> Result<RowSet> {
    let classes = ctx.seg_classes();
    let columns = if residual.eval.contains(&ResidualEval::ColumnBlocks) {
        CompiledColumnFilter::compile(ctx.schema, &residual.filter)
    } else {
        None
    };
    let mut segs: Vec<(SegmentId, RoaringBitmap)> = Vec::new();
    let mut eval_segment = |seg: SegmentId, candidates: Option<RoaringBitmap>| -> Result<()> {
        let eval = classes
            .class_of(seg)
            .and_then(|c| residual.eval.get(c).copied())
            .unwrap_or(ResidualEval::RowView);
        let bitmap = match (eval, &columns, candidates) {
            (ResidualEval::ColumnBlocks, Some(compiled), Some(candidates)) => {
                debug_assert!(ctx.snap.get(seg).is_some_and(|e| {
                    e.meta.state == SegmentState::Sealed && e.meta.flags & SEG_FLAG_HAS_COLUMNS != 0
                }));
                eval_column_filter_segment(ctx.storage, compiled, seg, &candidates)?
            }
            (ResidualEval::MixedDetached, _, Some(candidates)) => {
                let mut bitmap = RoaringBitmap::new();
                for_each_batch(seg, &candidates, |batch| {
                    let matched = filter_rows_mixed_batch(
                        ctx.storage,
                        ctx.schema,
                        ctx.fts,
                        &residual.filter,
                        batch,
                    )?;
                    for (&row, ok) in batch.iter().zip(matched) {
                        if ok {
                            bitmap.insert(row.local());
                        }
                    }
                    Ok(())
                })?;
                bitmap
            }
            // Without a seed, scanning the segment's rows beats point lookups.
            (_, _, candidates) if seed.is_none() => {
                drop(candidates);
                let mut bitmap = RoaringBitmap::new();
                ctx.storage.visit_segment_rows(seg, |row, bytes| {
                    if ctx.snap.is_live(row) && row_matches(ctx, residual, bytes)? {
                        bitmap.insert(row.local());
                    }
                    Ok(())
                })?;
                bitmap
            }
            (_, _, Some(candidates)) => {
                let mut bitmap = RoaringBitmap::new();
                for_each_batch(seg, &candidates, |batch| {
                    let slices = ctx.storage.multi_get_row_bytes_pinned(batch)?;
                    for (&row, slice) in batch.iter().zip(slices.iter()) {
                        let slice = slice.as_ref().ok_or_else(|| {
                            TreeError::InvariantViolation(format!("row {row:?} missing in cf_rows"))
                        })?;
                        if row_matches(ctx, residual, slice)? {
                            bitmap.insert(row.local());
                        }
                    }
                    Ok(())
                })?;
                bitmap
            }
            (_, _, None) => return Ok(()),
        };
        if !bitmap.is_empty() {
            segs.push((seg, bitmap));
        }
        Ok(())
    };
    match seed {
        Some(seed) => {
            for &(seg, ref bitmap) in seed.segments() {
                if let Some(candidates) = live_candidates(ctx, seg, bitmap)
                    && !candidates.is_empty()
                {
                    eval_segment(seg, Some(candidates))?;
                }
            }
        }
        None => {
            for seg in ctx.snap.visible_segments() {
                eval_segment(seg, ctx.snap.live_bitmap(seg))?;
            }
        }
    }
    Ok(RowSet::from_sorted_segs(segs))
}

/// The rows of `bitmap` that are live in `seg`, or `None` when the segment is not readable.
fn live_candidates(
    ctx: &PlanContext<'_>,
    seg: SegmentId,
    bitmap: &RoaringBitmap,
) -> Option<RoaringBitmap> {
    if !ctx.snap.is_visible_segment(seg) {
        return None;
    }
    if ctx.snap.segment_has_deletes(seg) {
        return ctx.snap.live_bitmap(seg).map(|live| bitmap & live);
    }
    let count = ctx.snap.segment_row_count(seg).unwrap_or(0);
    if bitmap.max().is_some_and(|m| m >= count) {
        let mut valid = RoaringBitmap::new();
        valid.insert_range(0..count);
        Some(bitmap & valid)
    } else {
        Some(bitmap.clone())
    }
}

fn for_each_batch(
    seg: SegmentId,
    candidates: &RoaringBitmap,
    mut visit: impl FnMut(&[RowId]) -> Result<()>,
) -> Result<()> {
    let mut batch = Vec::with_capacity(ROW_BATCH);
    for local in candidates {
        batch.push(RowId::new(seg, local));
        if batch.len() == ROW_BATCH {
            visit(&batch)?;
            batch.clear();
        }
    }
    if !batch.is_empty() {
        visit(&batch)?;
    }
    Ok(())
}

fn row_matches(ctx: &PlanContext<'_>, residual: &ResidualPlan, bytes: &[u8]) -> Result<bool> {
    RowView::parse(bytes)?.matches_filter(
        ctx.schema,
        &residual.filter,
        &mut |kind, attr, query, last_as_prefix, val| {
            ctx.fts
                .matches_fts_attr(ctx.schema, kind, attr, query, last_as_prefix, val)
        },
    )
}
