//! Bounded resident cache of flat per-segment `cf_rabitq_codes` slabs.

use std::collections::VecDeque;
use std::sync::Arc;

use izzydb_core::config::SegmentId;

/// Default memory cap for resident sealed-segment 4-bit RaBitQ code slabs (`1 GiB`).
pub const DEFAULT_RABITQ_CACHE_BYTES: usize = 1024 * 1024 * 1024;

/// Bounded resident cache storing one contiguous `row_count * stride` byte slab per cached
/// sealed segment (`cf_rabitq_codes`).
///
/// Eliminates chunk-boundary math, mask-tail cache misses, and DTLB fragmentation on hot
/// `RabitqScan` loops: row `(seg, local)` reads `&slab[local * stride ..]` directly while FIFO
/// segment eviction caps resident memory strictly within `max_bytes`.
///
/// ```text
/// if let Some(slab) = cache.segment_slab(seg) {
///     score_packed_4bit_batch(slab, locals, stride, ...);
/// }
/// ```
pub struct RabitqCodeCache {
    /// Strict maximum resident payload byte budget before FIFO segment eviction.
    max_bytes: usize,
    /// Current sum of byte lengths across all resident `Arc<[u8]>` segment slabs.
    cached_bytes: usize,
    /// Contiguous per-segment code slabs indexed directly by `seg as usize`.
    segments: Vec<Option<Arc<[u8]>>>,
    /// FIFO insertion order of resident segment ids for eviction.
    order: VecDeque<SegmentId>,
}

impl RabitqCodeCache {
    /// Create an empty cache bounded by `max_bytes`.
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            cached_bytes: 0,
            segments: Vec::new(),
            order: VecDeque::new(),
        }
    }

    /// Return the configured byte capacity of this cache.
    #[inline]
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Return the current resident byte footprint.
    #[inline]
    pub fn cached_bytes(&self) -> usize {
        self.cached_bytes
    }

    /// Look up the contiguous flat slab for `seg`, if resident.
    #[inline]
    pub fn segment_slab(&self, seg: SegmentId) -> Option<&Arc<[u8]>> {
        self.segments.get(seg as usize).and_then(Option::as_ref)
    }

    /// Insert a flat segment slab for `seg`, evicting oldest segments FIFO if needed.
    /// Returns `false` if `slab.len() > max_bytes`.
    pub fn insert_segment(&mut self, seg: SegmentId, slab: Arc<[u8]>) -> bool {
        let new_len = slab.len();
        if new_len > self.max_bytes {
            return false;
        }
        let s_idx = seg as usize;
        if s_idx >= self.segments.len() {
            self.segments.resize_with(s_idx + 1, || None);
        }
        if let Some(prev) = self.segments[s_idx].take() {
            self.cached_bytes = self.cached_bytes.saturating_sub(prev.len());
            self.order.retain(|&s| s != seg);
        }

        while self.cached_bytes.saturating_add(new_len) > self.max_bytes {
            let Some(old_seg) = self.order.pop_front() else {
                break;
            };
            if let Some(slot) = self.segments.get_mut(old_seg as usize)
                && let Some(old_slab) = slot.take()
            {
                self.cached_bytes = self.cached_bytes.saturating_sub(old_slab.len());
            }
        }

        self.segments[s_idx] = Some(slab);
        self.cached_bytes += new_len;
        self.order.push_back(seg);
        true
    }

    /// Drop any cached slab belonging to retired/dropped `seg`.
    pub fn remove_segment(&mut self, seg: SegmentId) {
        let s_idx = seg as usize;
        if let Some(slot) = self.segments.get_mut(s_idx)
            && let Some(old_slab) = slot.take()
        {
            self.cached_bytes = self.cached_bytes.saturating_sub(old_slab.len());
            self.order.retain(|&s| s != seg);
        }
    }

    /// Clear all cached slabs (used if global `routing_ref` ever resets).
    pub fn clear(&mut self) {
        self.segments.clear();
        self.order.clear();
        self.cached_bytes = 0;
    }
}
