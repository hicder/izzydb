//! Strategy 4: per-segment posting intersection over `RowSet`.

use roaring::RoaringBitmap;
use izzydb_core::config::SegmentId;
use izzydb_core::error::Result;
use izzydb_core::rowset::RowSet;
use izzydb_storage::codec::{
    SegPostingView, encode_present_attr_key,
};

use super::*;

impl AttrAccs {
    // ---- Strategy 4: per-segment posting intersection over `RowSet` ----------------------

    pub(super) fn accumulate_rowset_postings(&mut self, env: &PlanContext<'_>, pop: &RowSet) -> Result<()> {
        if self.accs.is_empty() || pop.is_empty() {
            return Ok(());
        }
        for acc in &mut self.accs {
            let effective_mask = |seg: SegmentId| -> Option<&RoaringBitmap> { pop.segment(seg) };

            if acc.need_present {
                let key = encode_present_attr_key(acc.attr_id);
                env.storage
                    .visit_attr_postings_for_value(&key, |seg, bytes| {
                        let Some(pop_bm) = effective_mask(seg) else {
                            return Ok(());
                        };
                        acc.present += SegPostingView::parse(bytes)?.and_count(pop_bm)?;
                        Ok(())
                    })?;
            }

            if acc.need_values || !acc.array_ranges.is_empty() {
                for ar in &mut acc.array_ranges {
                    ar.scratch.clear();
                }
                let sel = acc.sel.clone();
                let need_values = acc.need_values;
                let AttrAcc {
                    values,
                    array_ranges,
                    attr_id,
                    type_tag,
                    ..
                } = acc;
                let visit_posting = |val: &[u8], seg: SegmentId, bytes: &[u8]| -> Result<bool> {
                    if sel.past_end(val) {
                        return Ok(false);
                    }
                    let Some(mask) = effective_mask(seg) else {
                        return Ok(true);
                    };
                    let view = SegPostingView::parse(bytes)?;
                    if need_values {
                        let c = view.and_count(mask)?;
                        if c > 0 {
                            bump(values, val, c);
                        }
                    }
                    for ar in array_ranges.iter_mut() {
                        let n_buckets = ar.ranges.len();
                        for (b, r) in ar.ranges.iter().enumerate() {
                            if r.contains(val) {
                                let sb = ar
                                    .scratch
                                    .entry(seg)
                                    .or_insert_with(|| vec![RoaringBitmap::new(); n_buckets]);
                                view.or_into_masked(mask, &mut sb[b])?;
                            }
                        }
                    }
                    Ok(true)
                };
                env.storage.visit_attr_postings_range(
                    *attr_id,
                    *type_tag,
                    sel.start(),
                    visit_posting,
                )?;
                for ar in &mut acc.array_ranges {
                    for seg_buckets in ar.scratch.values() {
                        for (b, bm) in seg_buckets.iter().enumerate() {
                            ar.counts[b] += bm.len();
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
