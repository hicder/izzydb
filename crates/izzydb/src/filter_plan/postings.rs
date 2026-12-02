//! Posting and range loading.

use std::collections::BTreeMap;

use roaring::RoaringBitmap;

use izzydb_core::config::{AttrId, SegmentId};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::rowset::{Liveness, RowSet};
use izzydb_core::schema::{ColumnStorage, SchemaEntry};
use izzydb_storage::codec::{SegBitsetAccum, SegPostingView};
use izzydb_storage::bsi::{
    BSI_BASE_PLANE, BSI_CHUNK_ROWS, BSI_PRESENT_PLANE, BSI_WORDS, BsiChunk, decode_base,
    decode_plane,
};
use izzydb_storage::{SegmentTableSnapshot, Storage};

use crate::detached::{apply_overwritten_correction_for_filter, block_slot_matches_any_encoded};
use crate::planner::{EncodedRange, ExecStats, PlanContext, RangeAccess, RangeAccessPlan};

pub(super) fn load_postings_for_keys(
    ctx: &PlanContext<'_>,
    entry: &SchemaEntry,
    attr_keys: &[Vec<u8>],
) -> Result<RowSet> {
    let (storage, snap): (&Storage, &SegmentTableSnapshot) = (ctx.storage, &ctx.snap);
    let mut by_seg: BTreeMap<SegmentId, RoaringBitmap> = BTreeMap::new();
    if entry.storage == ColumnStorage::Detached {
        if attr_keys.is_empty() {
            return Ok(RowSet::empty());
        }
        let col_gen = ctx.detached_gen(entry.id);
        let is_present_only = attr_keys.iter().any(|k| k.len() == 3);
        let mut enc_targets: Vec<Vec<u8>> = if is_present_only {
            Vec::new()
        } else {
            attr_keys.iter().map(|k| k[3..].to_vec()).collect()
        };
        enc_targets.sort_unstable();
        enc_targets.dedup();
        for key in attr_keys {
            let tag = key[2];
            storage.visit_detached_postings_for_value(
                entry.id,
                col_gen,
                tag,
                &key[3..],
                |seg, bytes| {
                    if !snap.is_visible_segment(seg) {
                        return Ok(());
                    }
                    let dst = by_seg.entry(seg).or_default();
                    SegPostingView::parse(bytes)?.or_into(dst)?;
                    Ok(())
                },
            )?;
        }
        apply_overwritten_correction_for_filter(
            storage,
            snap,
            entry,
            col_gen,
            &mut by_seg,
            |view, slot| {
                if is_present_only {
                    Ok(true)
                } else {
                    block_slot_matches_any_encoded(view, slot, &enc_targets)
                }
            },
        )?;
        Ok(finalize_seg_map(snap, by_seg))
    } else if let [attr_key] = attr_keys {
        let mut by_seg: BTreeMap<SegmentId, RoaringBitmap> = BTreeMap::new();
        storage.visit_attr_postings_for_value(attr_key, |seg, bytes| {
            if !snap.is_visible_segment(seg) {
                return Ok(());
            }
            let dst = by_seg.entry(seg).or_default();
            SegPostingView::parse(bytes)?.or_into(dst)?;
            Ok(())
        })?;
        Ok(finalize_seg_map(snap, by_seg))
    } else {
        let mut accum: BTreeMap<SegmentId, SegBitsetAccum> = BTreeMap::new();
        for key in attr_keys {
            merge_postings_for_key(storage, snap, key, &mut accum)?;
        }
        Ok(finalize_accum_map(snap, accum))
    }
}

fn merge_postings_for_key(
    storage: &Storage,
    snap: &SegmentTableSnapshot,
    attr_key: &[u8],
    by_seg: &mut BTreeMap<SegmentId, SegBitsetAccum>,
) -> Result<()> {
    storage.visit_attr_postings_for_value(attr_key, |seg, bytes| {
        if !snap.is_visible_segment(seg) {
            return Ok(());
        }
        let view = SegPostingView::parse(bytes)?;
        let acc = by_seg.entry(seg).or_default();
        view.or_into_accum(acc)?;
        Ok(())
    })
}

fn finalize_seg_map(
    snap: &SegmentTableSnapshot,
    by_seg: BTreeMap<SegmentId, RoaringBitmap>,
) -> RowSet {
    let pairs: Vec<(SegmentId, RoaringBitmap)> = by_seg.into_iter().collect();
    RowSet::from_sorted_segs(pairs).into_live(snap)
}

fn finalize_accum_map(
    snap: &SegmentTableSnapshot,
    by_seg: BTreeMap<SegmentId, SegBitsetAccum>,
) -> RowSet {
    let pairs: Vec<(SegmentId, RoaringBitmap)> = by_seg
        .into_iter()
        .map(|(seg, acc)| (seg, acc.into_roaring()))
        .collect();
    RowSet::from_sorted_segs(pairs).into_live(snap)
}

/// Union the postings of every value inside `range`, reading each eligible segment through the
/// access path the plan chose for its class.
pub(super) fn load_postings_range(
    ctx: &PlanContext<'_>,
    range: &EncodedRange,
    access: &RangeAccessPlan,
    stats: &mut ExecStats,
) -> Result<RowSet> {
    let entry = ctx.schema.get_by_id(range.attr).ok_or_else(|| {
        TreeError::InvariantViolation(format!("planned attribute {} is not in schema", range.attr))
    })?;
    let (attr_id, tag) = (range.attr, range.tag);
    stats.range_zones_checked += access.checked as usize;
    stats.range_segments_pruned += access.pruned as usize;
    let eligible_segs = &access.eligible;
    if eligible_segs.is_empty() {
        return Ok(RowSet::empty());
    }

    let mut by_seg: BTreeMap<SegmentId, RoaringBitmap> = BTreeMap::new();
    let mut resolved_segs = RoaringBitmap::new();
    let classes = ctx.seg_classes();
    for (id, class, members) in classes.iter() {
        if access.by_class.get(id) != Some(&RangeAccess::Bsi) {
            continue;
        }
        debug_assert!(class.sealed && entry.storage == ColumnStorage::Inline);
        for seg in eligible_segs & members {
            if let Some(bm) = load_bsi_segment(ctx.storage, &ctx.snap, seg, attr_id, range)? {
                resolved_segs.insert(seg);
                stats.bsi_segments_evaluated += 1;
                if !bm.is_empty() {
                    by_seg.insert(seg, bm);
                }
            }
        }
    }

    let start_val = range.start();
    let mut visited_segs = resolved_segs.clone();

    if entry.storage == ColumnStorage::Detached {
        let col_gen = ctx.detached_gen(attr_id);
        ctx.storage.visit_detached_postings_range(
            attr_id,
            col_gen,
            tag,
            start_val,
            |val_bytes, seg, bytes| {
                if range.before(val_bytes) {
                    return Ok(true);
                }
                if range.past(val_bytes) {
                    return Ok(false);
                }
                if !eligible_segs.contains(seg) {
                    return Ok(true);
                }
                visited_segs.insert(seg);
                let dst = by_seg.entry(seg).or_default();
                SegPostingView::parse(bytes)?.or_into(dst)?;
                Ok(true)
            },
        )?;
        let mut buf = Vec::new();
        apply_overwritten_correction_for_filter(
            ctx.storage,
            &ctx.snap,
            entry,
            col_gen,
            &mut by_seg,
            |view, slot| {
                let mut matched = false;
                view.for_each_encoded_value(slot, &mut buf, |val_bytes| {
                    if !range.before(val_bytes) && !range.past(val_bytes) {
                        matched = true;
                    }
                })?;
                Ok(matched)
            },
        )?;
    } else if resolved_segs != *eligible_segs {
        // Skipped entirely when the bit-sliced index answered every eligible segment.
        let mut accum: BTreeMap<SegmentId, SegBitsetAccum> = BTreeMap::new();
        ctx.storage.visit_attr_postings_range(
            attr_id,
            tag,
            start_val,
            |val_bytes, seg, bytes| {
                if range.before(val_bytes) {
                    return Ok(true);
                }
                if range.past(val_bytes) {
                    return Ok(false);
                }
                if !eligible_segs.contains(seg) || resolved_segs.contains(seg) {
                    return Ok(true);
                }
                visited_segs.insert(seg);
                let view = SegPostingView::parse(bytes)?;
                let acc = accum.entry(seg).or_default();
                view.or_into_accum(acc)?;
                Ok(true)
            },
        )?;
        for (seg, acc) in accum {
            let rb = acc.into_roaring();
            let entry = by_seg.entry(seg).or_default();
            *entry |= rb;
        }
    }

    stats.range_segments_visited += visited_segs.len() as usize;
    let pairs: Vec<(SegmentId, RoaringBitmap)> = by_seg.into_iter().collect();
    Ok(RowSet::from_sorted_segs(pairs).into_live(&*ctx.snap))
}

/// Load and evaluate the bit-sliced index for one segment.
///
/// Returns `None` when the segment has no complete BSI for `attr_id`, in which case the caller
/// falls back to value-major postings.
fn load_bsi_segment(
    storage: &Storage,
    snap: &SegmentTableSnapshot,
    seg: SegmentId,
    attr_id: AttrId,
    range: &EncodedRange,
) -> Result<Option<RoaringBitmap>> {
    let ordered_bound = |bound: &Option<&(Vec<u8>, bool)>| -> Option<Option<(u64, bool)>> {
        match bound {
            None => Some(None),
            Some((bytes, incl)) if bytes.len() == 8 => {
                Some(Some((u64::from_be_bytes(bytes.as_slice().try_into().unwrap()), *incl)))
            }
            Some(_) => None,
        }
    };
    let Some(lo_bound) = ordered_bound(&range.lo.as_ref()) else {
        return Ok(None);
    };
    let Some(hi_bound) = ordered_bound(&range.hi.as_ref()) else {
        return Ok(None);
    };
    let row_count = snap.segment_row_count(seg).unwrap_or(0);
    if row_count == 0 {
        return Ok(Some(RoaringBitmap::new()));
    }
    let chunks = row_count.div_ceil(BSI_CHUNK_ROWS);
    let mut out = RoaringBitmap::new();
    for chunk in 0..chunks {
        let Some(base_bytes) = storage.get_bsi_plane(seg, attr_id, chunk, BSI_BASE_PLANE)? else {
            return Ok(None);
        };
        let Some(present_bytes) = storage.get_bsi_plane(seg, attr_id, chunk, BSI_PRESENT_PLANE)?
        else {
            return Ok(None);
        };
        let Some((base, width)) = decode_base(&base_bytes) else {
            return Err(TreeError::CorruptedData(format!(
                "invalid cf_bsi base record for seg {seg} attr {attr_id} chunk {chunk}"
            )));
        };
        let Some(present) = decode_plane(&present_bytes) else {
            return Err(TreeError::CorruptedData(format!(
                "invalid cf_bsi presence plane for seg {seg} attr {attr_id} chunk {chunk}"
            )));
        };
        let keys: Vec<(SegmentId, AttrId, u32, u8)> =
            (0..width).map(|plane| (seg, attr_id, chunk, plane)).collect();
        let slices = storage.multi_get_bsi_planes_pinned(&keys)?;
        let mut planes: Vec<(u8, Option<Box<[u64; BSI_WORDS]>>)> =
            Vec::with_capacity(keys.len());
        for (&(_, _, _, plane), slice) in keys.iter().zip(slices.iter()) {
            let decoded = match slice.as_ref() {
                Some(bytes) => Some(decode_plane(bytes).ok_or_else(|| {
                    TreeError::CorruptedData(format!(
                        "invalid cf_bsi value plane {plane} for seg {seg} attr {attr_id} chunk {chunk}"
                    ))
                })?),
                None => None,
            };
            planes.push((plane, decoded));
        }
        let chunk_bsi = BsiChunk::new(base, width, present, planes);
        let mut mask = match lo_bound {
            Some((lo, true)) => chunk_bsi.greater_equal(lo),
            Some((lo, false)) => chunk_bsi.greater_than(lo),
            None => *chunk_bsi.present,
        };
        if let Some((hi, incl)) = hi_bound {
            let hi_mask = if incl {
                chunk_bsi.less_equal(hi)
            } else {
                chunk_bsi.less_than(hi)
            };
            BsiChunk::intersect(&mut mask, &hi_mask);
        }
        BsiChunk::to_bitmap(&mask, chunk, &mut out);
    }
    Ok(Some(out))
}
