//! SIMD-accelerated RaBitQ leaf scoring across AVX-512, x86 POPCNT, NEON, and scalar backends.

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod aarch64;
mod scalar;
#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
mod x86;

use crate::quantizer::QuantizedQueryMeta;
use izzydb_core::config::{DistanceMetric, DocId};

pub const METRIC_L2: u8 = DistanceMetric::L2Squared as u8;
pub const METRIC_COSINE: u8 = DistanceMetric::Cosine as u8;
pub const METRIC_DOT: u8 = DistanceMetric::DotProduct as u8;

/// Candidate scored during Stage 1 RaBitQ leaf scanning.
#[derive(Debug, Clone, Copy)]
pub struct LeafCandidate {
    pub doc_id: DocId,
    pub dist: f32,
    /// Lower bound on the exact distance (`est_dist - f_error * g_error`); equal to `dist`
    /// when no error-bound pruning state was available for the scoring kernel.
    pub lower_bound: f32,
}

/// Surviving leaf-slot candidate emitted by the slot-returning Fastscan kernels before
/// `RowId` resolution (used by 2-bit inline refinement to avoid touching `row_ids` for
/// pruned slots).
///
/// ```text
/// let mut hits = Vec::new();
/// score_leaf_fastscan_slots_masked(&params, Some(&mask), &mut hits);
/// for hit in hits {
///     let row = view.row_id(hit.slot as usize);
/// }
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FastscanSlotCandidate {
    /// Leaf-local slot index (`0..slot_cap`).
    pub slot: u32,
    /// Estimated squared-residual distance from the stored 1-bit code.
    pub dist: f32,
    /// Per-slot lower bound (`dist - err_scale * f_error * g_error`, clamped for non-dot).
    pub lower_bound: f32,
}

/// Row-id resolver handed to the Fastscan kernels so compact segment-run leaves only
/// resolve ids for surviving lanes while raw leaves stay a direct 8-byte load.
///
/// ```text
/// match view.row_ids() {
///     FastscanRowIds::RawU64(bytes) => { let _ = &bytes[0..8]; }
///     FastscanRowIds::CompactRuns { runs_bytes, locals_bytes } => {
///         let _ = (runs_bytes.len(), locals_bytes.len());
///     }
/// }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FastscanRowIds<'a> {
    /// Raw little-endian `u64` `RowId` per slot (`padded_slots * 8` bytes).
    RawU64(&'a [u8]),
    /// Compact segment-run encoding: `runs_bytes` starts with `num_runs: u16 LE`
    /// followed by `num_runs × { seg_id: u32 LE, count: u16 LE }`, and `locals_bytes`
    /// holds `padded_slots × u16 LE` local ids.
    CompactRuns {
        /// Encoded run table (`2 + num_runs * 6` bytes).
        runs_bytes: &'a [u8],
        /// Per-slot little-endian `u16` local ids (`padded_slots * 2` bytes).
        locals_bytes: &'a [u8],
    },
}

impl FastscanRowIds<'_> {
    /// Resolve the raw `RowId` value of `slot`.
    #[inline]
    pub fn get(&self, slot: usize) -> u64 {
        match *self {
            Self::RawU64(bytes) => {
                let off = slot * 8;
                u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
            }
            Self::CompactRuns {
                runs_bytes,
                locals_bytes,
            } => {
                let num_runs =
                    u16::from_le_bytes([runs_bytes[0], runs_bytes[1]]) as usize;
                let mut remaining = slot;
                let mut off = 2usize;
                let mut seg = 0u32;
                for _ in 0..num_runs {
                    seg = u32::from_le_bytes(
                        runs_bytes[off..off + 4].try_into().unwrap(),
                    );
                    let count = u16::from_le_bytes([
                        runs_bytes[off + 4],
                        runs_bytes[off + 5],
                    ]) as usize;
                    if remaining < count {
                        break;
                    }
                    remaining -= count;
                    off += 6;
                }
                let loff = slot * 2;
                let local =
                    u16::from_le_bytes([locals_bytes[loff], locals_bytes[loff + 1]]) as u64;
                ((seg as u64) << 32) | local
            }
        }
    }
}

/// Nibble popcount table shared by the Fastscan kernels computing `p_x` on the fly.
pub(super) const NIBBLE_POPCOUNT_LUT: [u8; 16] = [
    0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
];

/// Parameters needed to batch-score a packed leaf node using RaBitQ bitwise popcount.
///
/// `codes_bytes` is laid out in 8-entry SIMD tiles:
/// `tile = slot / 8`, `lane = slot % 8`, word `w` of `slot` is at
/// `((tile * rabitq_words + w) * 8 + lane) * 8`.
/// `doc_ids_bytes`, `code_popcounts_bytes`, `res_norm_sqs_bytes`, and `scales_bytes`
/// are padded to `slot_cap.next_multiple_of(8)` entries so SIMD loops never read out of bounds.
pub struct RabitqLeafScoreParams<'a> {
    pub slot_cap: usize,
    pub rabitq_words: usize,
    pub popcount_u32: bool,
    pub doc_ids_bytes: &'a [u8],
    pub codes_bytes: &'a [u8],
    pub code_popcounts_bytes: &'a [u8],
    pub res_norm_sqs_bytes: &'a [u8],
    pub scales_bytes: &'a [u8],
    pub q0: &'a [u64],
    pub q1: &'a [u64],
    pub q2: &'a [u64],
    pub q3: &'a [u64],
    pub vl: f32,
    pub delta: f32,
    pub sum_q: f32,
    pub inv_sqrt_padded_dim: f32,
    pub q_res_norm_sq: f32,
    pub zero_res_dist: f32,
    pub metric: DistanceMetric,
}

/// Parameters for scoring a Fastscan v5 packed leaf (32-wide transposed nibble codes,
/// compact/raw row ids, `f16` or `f32` per-slot factors, and on-the-fly `p_x` from a
/// nibble-popcount LUT).
///
/// `codes_bytes` holds, per 32-slot block and per 4-dimension subquantizer, 16 bytes where
/// byte `i` packs the 4-bit subcodes of slots `32*block + 2*i` (low nibble) and
/// `32*block + 2*i + 1` (high nibble). `q_values[j]` is the 4-bit quantized rotated query
/// coordinate for dimension `j` (see `pack_query_values`), so a subquantizer LUT entry is
/// `sum(bit_j * q_values[4*s + j])`. `f_errors_bytes` is the stored per-slot error factor
/// (confidence applied once at encode time); `g_error` is the raw query factor.
///
/// ```text
/// let hits: Vec<LeafCandidate> = {
///     let mut v = Vec::new();
///     score_leaf_fastscan(&params, &mut v);
///     v
/// };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct FastscanLeafScoreParams<'a> {
    /// Live slot capacity (`slot_cap` from the leaf header).
    pub slot_cap: usize,
    /// Padded dimension (multiple of 64).
    pub padded_dim: usize,
    /// Row-id resolver (raw `u64` array or compact segment runs).
    pub row_ids: FastscanRowIds<'a>,
    /// Transposed nibble codes: `ceil(slot_cap/32) * (padded_dim/4) * 16` bytes.
    pub codes_bytes: &'a [u8],
    /// Per-slot squared residual norms padded to multiple of 8, `f16` or `f32` little-endian.
    pub res_norm_sqs_bytes: &'a [u8],
    /// Per-slot scales padded to multiple of 8, `f16` or `f32` little-endian.
    pub scales_bytes: &'a [u8],
    /// Per-slot stored RaBitQ error factors padded to multiple of 8, `f16` or `f32` LE.
    pub f_errors_bytes: &'a [u8],
    /// `true` when the three factor arrays hold IEEE-754 binary16 `u16` values (2 B per
    /// slot); `false` when they hold `f32` (4 B per slot).
    pub factors_f16: bool,
    /// Per-dimension 4-bit quantized query values (`padded_dim` entries, `0..=15`).
    pub q_values: &'a [u8],
    /// Minimum quantized query value (dequantization offset `vl`).
    pub vl: f32,
    /// Quantization step `delta` (`(max - min) / 15`).
    pub delta: f32,
    /// Exact sum of the query residual coordinates (`sum(rot_q - rot_centroid)` or
    /// `sum(rot_q)` for `DotProduct`).
    pub sum_q: f32,
    /// `1 / sqrt(padded_dim)` query normalization factor.
    pub inv_sqrt_padded_dim: f32,
    /// Squared residual norm `||q - c||^2` (`0` for `DotProduct`).
    pub q_res_norm_sq: f32,
    /// Exact search distance when a slot's residual norm is zero.
    pub zero_res_dist: f32,
    /// Distance metric governing the returned `dist` scale.
    pub metric: DistanceMetric,
    /// Raw per-leaf query error factor (no confidence multiplier; see `query_error_factor`).
    pub g_error: f32,
    /// When set, slots whose lower bound exceeds this threshold are pruned in-register
    /// (only surviving lanes are materialized into `out`).
    pub prune_threshold: Option<f32>,
}

/// Parameters for batched per-leaf inline 2-bit RaBitQ refinement of Fastscan survivors.
///
/// Carries the leaf's transposed 1-bit codes, slot-major 2-bit extension codes, factor
/// arrays, row-id resolver, and the per-leaf query residual so one CPU-feature dispatch
/// refines every surviving slot of the leaf without reconstructing intermediate word buffers.
///
/// ```text
/// let params = FastscanEx1RefineParams {
///     padded_dim, rabitq_words, row_ids: view.row_ids(),
///     codes_bytes: view.codes_bytes, ex_codes_bytes: view.ex_codes_bytes,
///     res_norm_sqs_bytes: view.res_norm_sqs_bytes,
///     ex_scales_bytes: view.ex_scales_bytes, factors_f16: true,
///     rot_q_diff: &rot_diff, sum_rot_q, q_res_norm_sq, zero_res_dist, g_error,
///     metric, prune_threshold: None,
/// };
/// refine_ex1_fastscan_slots(&params, &slot_hits, &mut candidates, None);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct FastscanEx1RefineParams<'a> {
    /// Padded dimension of the leaf (`rabitq_words * 64`).
    pub padded_dim: usize,
    /// Number of 64-bit RaBitQ words per code (`padded_dim / 64`).
    pub rabitq_words: usize,
    /// Row-id resolver for surviving slots.
    pub row_ids: FastscanRowIds<'a>,
    /// Transposed 1-bit Fastscan codes for all slots in the leaf.
    pub codes_bytes: &'a [u8],
    /// Slot-major inline 2-bit extension codes (`padded_slots * rabitq_words * 8` bytes).
    pub ex_codes_bytes: &'a [u8],
    /// Per-slot squared residual norms (`f16` or `f32` LE, padded to `padded_slots`).
    pub res_norm_sqs_bytes: &'a [u8],
    /// Per-slot 2-bit extension scales (`f16` or `f32` LE, padded to `padded_slots`).
    pub ex_scales_bytes: &'a [u8],
    /// `true` when `res_norm_sqs_bytes` and `ex_scales_bytes` hold `f16` values; `false`
    /// when they hold `f32` values.
    pub factors_f16: bool,
    /// Per-leaf rotated query residual (`padded_dim` values; rotated query for `DotProduct`).
    pub rot_q_diff: &'a [f32],
    /// Exact sum of `rot_q_diff` coordinates.
    pub sum_rot_q: f32,
    /// Squared residual norm `||q - c||^2` (`0` for `DotProduct`).
    pub q_res_norm_sq: f32,
    /// Exact search distance when a slot's residual norm is zero.
    pub zero_res_dist: f32,
    /// Raw per-leaf query error factor (without confidence multiplier).
    pub g_error: f32,
    /// Distance metric governing the returned distance scale.
    pub metric: DistanceMetric,
    /// When set, refined candidates whose lower bound exceeds this threshold are dropped.
    pub prune_threshold: Option<f32>,
}

/// Score all `slot_cap` vectors in a packed leaf and append [`LeafCandidate`]s to `out`.
pub fn score_leaf_rabitq(params: &RabitqLeafScoreParams<'_>, out: &mut Vec<LeafCandidate>) {
    score_leaf_rabitq_masked(params, None, out);
}

/// Score a Fastscan v5 leaf (all slots) and append surviving [`LeafCandidate`]s to `out`.
pub fn score_leaf_fastscan(params: &FastscanLeafScoreParams<'_>, out: &mut Vec<LeafCandidate>) {
    score_leaf_fastscan_masked(params, None, out);
}

/// Score a Fastscan v5 leaf restricted to `allowed_slots` bits (or all slots when `None`).
pub fn score_leaf_fastscan_masked(
    params: &FastscanLeafScoreParams<'_>,
    allowed_slots: Option<&[u64]>,
    out: &mut Vec<LeafCandidate>,
) {
    if params.slot_cap == 0 {
        return;
    }
    if let Some(mask) = allowed_slots {
        debug_assert!(mask.len() * 64 >= params.slot_cap);
        if mask.iter().all(|&w| w == 0) {
            return;
        }
        dispatch_score_fastscan::<true, _>(params, mask, &mut |slot, dist, lower_bound| {
            out.push(LeafCandidate {
                doc_id: params.row_ids.get(slot as usize),
                dist,
                lower_bound,
            });
        });
    } else {
        dispatch_score_fastscan::<false, _>(params, &[], &mut |slot, dist, lower_bound| {
            out.push(LeafCandidate {
                doc_id: params.row_ids.get(slot as usize),
                dist,
                lower_bound,
            });
        });
    }
}

/// Score a Fastscan v5 leaf restricted to `allowed_slots` bits (or all slots when `None`),
/// returning surviving slot indices without resolving `RowId`s.
pub fn score_leaf_fastscan_slots_masked(
    params: &FastscanLeafScoreParams<'_>,
    allowed_slots: Option<&[u64]>,
    out: &mut Vec<FastscanSlotCandidate>,
) {
    if params.slot_cap == 0 {
        return;
    }
    if let Some(mask) = allowed_slots {
        debug_assert!(mask.len() * 64 >= params.slot_cap);
        if mask.iter().all(|&w| w == 0) {
            return;
        }
        dispatch_score_fastscan::<true, _>(params, mask, &mut |slot, dist, lower_bound| {
            out.push(FastscanSlotCandidate {
                slot,
                dist,
                lower_bound,
            });
        });
    } else {
        dispatch_score_fastscan::<false, _>(params, &[], &mut |slot, dist, lower_bound| {
            out.push(FastscanSlotCandidate {
                slot,
                dist,
                lower_bound,
            });
        });
    }
}

#[inline]
fn dispatch_score_fastscan<const MASKED: bool, F: FnMut(u32, f32, f32)>(
    params: &FastscanLeafScoreParams<'_>,
    allowed_slots: &[u64],
    emit: &mut F,
) {
    // The SIMD kernels accumulate in u16 lanes: weighted sums are bounded by
    // `15 * padded_dim`, which fits u16 for padded_dim <= 4096 (all realistic dims).
    if params.padded_dim <= 4096 {
        #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
        {
            if is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("ssse3")
                && is_x86_feature_detected!("fma")
            {
                // Safety: runtime-checked AVX-512BW + AVX2 + SSSE3 + FMA.
                unsafe {
                    match params.metric {
                        DistanceMetric::L2Squared => {
                            x86::score_leaf_fastscan_avx512::<METRIC_L2, MASKED, _>(params, allowed_slots, emit)
                        }
                        DistanceMetric::Cosine => {
                            x86::score_leaf_fastscan_avx512::<METRIC_COSINE, MASKED, _>(params, allowed_slots, emit)
                        }
                        DistanceMetric::DotProduct => {
                            x86::score_leaf_fastscan_avx512::<METRIC_DOT, MASKED, _>(params, allowed_slots, emit)
                        }
                    }
                }
                return;
            }
            if is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("ssse3")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("f16c")
            {
                // Safety: runtime-checked AVX2 + SSSE3 + FMA + F16C.
                unsafe {
                    match params.metric {
                        DistanceMetric::L2Squared => {
                            x86::score_leaf_fastscan_avx2::<METRIC_L2, MASKED, _>(params, allowed_slots, emit)
                        }
                        DistanceMetric::Cosine => {
                            x86::score_leaf_fastscan_avx2::<METRIC_COSINE, MASKED, _>(params, allowed_slots, emit)
                        }
                        DistanceMetric::DotProduct => {
                            x86::score_leaf_fastscan_avx2::<METRIC_DOT, MASKED, _>(params, allowed_slots, emit)
                        }
                    }
                }
                return;
            }
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            if cfg!(target_feature = "neon") || std::arch::is_aarch64_feature_detected!("neon") {
                // Safety: checked `neon` at compile/runtime.
                unsafe {
                    match params.metric {
                        DistanceMetric::L2Squared => {
                            aarch64::score_leaf_fastscan_neon::<METRIC_L2, MASKED, _>(params, allowed_slots, emit)
                        }
                        DistanceMetric::Cosine => {
                            aarch64::score_leaf_fastscan_neon::<METRIC_COSINE, MASKED, _>(params, allowed_slots, emit)
                        }
                        DistanceMetric::DotProduct => {
                            aarch64::score_leaf_fastscan_neon::<METRIC_DOT, MASKED, _>(params, allowed_slots, emit)
                        }
                    }
                }
                return;
            }
        }
    }
    match params.metric {
        DistanceMetric::L2Squared => {
            scalar::score_leaf_fastscan_scalar::<METRIC_L2, MASKED, _>(params, allowed_slots, emit)
        }
        DistanceMetric::Cosine => {
            scalar::score_leaf_fastscan_scalar::<METRIC_COSINE, MASKED, _>(params, allowed_slots, emit)
        }
        DistanceMetric::DotProduct => {
            scalar::score_leaf_fastscan_scalar::<METRIC_DOT, MASKED, _>(params, allowed_slots, emit)
        }
    }
}

/// Refine a 1-bit-surviving candidate with its inline 2-bit extended RaBitQ code.
///
/// Returns `(refined_dist, refined_lower_bound)` computed from the 2-bit levels
/// `x_bar[j] = 4*c_1[j] + 2*c_ex[j] - 3` and the calibrated
/// [`ex1_error_factor`](crate::quantizer::ex1_error_factor). `rot_q_diff` is the rotated
/// query residual (`rot_q` itself for `DotProduct`) and `sum_rot_q` its exact sum.
///
/// ```text
/// let (dist, lb) = refine_ex1_candidate(
///     &c1_words, &cex_words, &rot_diff, sum_rot_q,
///     res_norm_sq, ex_scale, q_res_norm_sq, zero_res_dist, g_error, metric,
/// );
/// ```
#[allow(clippy::too_many_arguments)]
pub fn refine_ex1_candidate(
    c1_words: &[u64],
    cex_words: &[u64],
    rot_q_diff: &[f32],
    sum_rot_q: f32,
    res_norm_sq: f32,
    ex_scale: f32,
    q_res_norm_sq: f32,
    zero_res_dist: f32,
    g_error: f32,
    metric: DistanceMetric,
) -> (f32, f32) {
    if res_norm_sq <= 0.0 || ex_scale <= 0.0 {
        return (zero_res_dist, zero_res_dist);
    }
    debug_assert_eq!(c1_words.len(), cex_words.len());
    debug_assert_eq!(c1_words.len() * 64, rot_q_diff.len());
    match metric {
        DistanceMetric::L2Squared => dispatch_refine_ex1::<METRIC_L2>(
            c1_words,
            cex_words,
            rot_q_diff,
            sum_rot_q,
            res_norm_sq,
            ex_scale,
            q_res_norm_sq,
            zero_res_dist,
            g_error,
        ),
        DistanceMetric::Cosine => dispatch_refine_ex1::<METRIC_COSINE>(
            c1_words,
            cex_words,
            rot_q_diff,
            sum_rot_q,
            res_norm_sq,
            ex_scale,
            q_res_norm_sq,
            zero_res_dist,
            g_error,
        ),
        DistanceMetric::DotProduct => dispatch_refine_ex1::<METRIC_DOT>(
            c1_words,
            cex_words,
            rot_q_diff,
            sum_rot_q,
            res_norm_sq,
            ex_scale,
            q_res_norm_sq,
            zero_res_dist,
            g_error,
        ),
    }
}

/// Refine a batch of Fastscan leaf survivors with their inline 2-bit extended RaBitQ codes.
///
/// Dispatches once per leaf on CPU features and metric, appending surviving
/// [`LeafCandidate`]s to `out` in `slot_hits` order after applying `params.prune_threshold`.
/// Zero residual norms return `zero_res_dist`; zero extension scales keep the incoming
/// 1-bit estimate; refined candidates increment `ex1_refined_count` when provided.
///
/// ```text
/// let mut out = Vec::new();
/// refine_ex1_fastscan_slots(&params, &slot_hits, &mut out, Some(&mut refined));
/// ```
pub fn refine_ex1_fastscan_slots(
    params: &FastscanEx1RefineParams<'_>,
    slot_hits: &[FastscanSlotCandidate],
    out: &mut Vec<LeafCandidate>,
    ex1_refined_count: Option<&mut usize>,
) {
    if slot_hits.is_empty() || params.padded_dim == 0 {
        return;
    }
    debug_assert_eq!(params.rabitq_words * 64, params.padded_dim);
    debug_assert_eq!(params.rot_q_diff.len(), params.padded_dim);
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("f16c") {
            // Safety: runtime-checked AVX-512F + F16C; buffer lengths validated by caller/tests.
            unsafe {
                match params.metric {
                    DistanceMetric::L2Squared => {
                        x86::refine_ex1_fastscan_slots_avx512::<METRIC_L2>(
                            params,
                            slot_hits,
                            out,
                            ex1_refined_count,
                        )
                    }
                    DistanceMetric::Cosine => {
                        x86::refine_ex1_fastscan_slots_avx512::<METRIC_COSINE>(
                            params,
                            slot_hits,
                            out,
                            ex1_refined_count,
                        )
                    }
                    DistanceMetric::DotProduct => {
                        x86::refine_ex1_fastscan_slots_avx512::<METRIC_DOT>(
                            params,
                            slot_hits,
                            out,
                            ex1_refined_count,
                        )
                    }
                }
            }
            return;
        }
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            // Safety: runtime-checked AVX2 + FMA + F16C; buffer lengths validated by caller/tests.
            unsafe {
                match params.metric {
                    DistanceMetric::L2Squared => {
                        x86::refine_ex1_fastscan_slots_avx2::<METRIC_L2>(
                            params,
                            slot_hits,
                            out,
                            ex1_refined_count,
                        )
                    }
                    DistanceMetric::Cosine => {
                        x86::refine_ex1_fastscan_slots_avx2::<METRIC_COSINE>(
                            params,
                            slot_hits,
                            out,
                            ex1_refined_count,
                        )
                    }
                    DistanceMetric::DotProduct => {
                        x86::refine_ex1_fastscan_slots_avx2::<METRIC_DOT>(
                            params,
                            slot_hits,
                            out,
                            ex1_refined_count,
                        )
                    }
                }
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if cfg!(target_feature = "neon") || std::arch::is_aarch64_feature_detected!("neon") {
            // Safety: checked `neon` at compile/runtime; buffer lengths validated by caller/tests.
            unsafe {
                match params.metric {
                    DistanceMetric::L2Squared => {
                        aarch64::refine_ex1_fastscan_slots_neon::<METRIC_L2>(
                            params,
                            slot_hits,
                            out,
                            ex1_refined_count,
                        )
                    }
                    DistanceMetric::Cosine => {
                        aarch64::refine_ex1_fastscan_slots_neon::<METRIC_COSINE>(
                            params,
                            slot_hits,
                            out,
                            ex1_refined_count,
                        )
                    }
                    DistanceMetric::DotProduct => {
                        aarch64::refine_ex1_fastscan_slots_neon::<METRIC_DOT>(
                            params,
                            slot_hits,
                            out,
                            ex1_refined_count,
                        )
                    }
                }
            }
            return;
        }
    }
    match params.metric {
        DistanceMetric::L2Squared => scalar::refine_ex1_fastscan_slots_scalar::<METRIC_L2>(
            params,
            slot_hits,
            out,
            ex1_refined_count,
        ),
        DistanceMetric::Cosine => scalar::refine_ex1_fastscan_slots_scalar::<METRIC_COSINE>(
            params,
            slot_hits,
            out,
            ex1_refined_count,
        ),
        DistanceMetric::DotProduct => scalar::refine_ex1_fastscan_slots_scalar::<METRIC_DOT>(
            params,
            slot_hits,
            out,
            ex1_refined_count,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn dispatch_refine_ex1<const METRIC: u8>(
    c1_words: &[u64],
    cex_words: &[u64],
    rot_q_diff: &[f32],
    sum_rot_q: f32,
    res_norm_sq: f32,
    ex_scale: f32,
    q_res_norm_sq: f32,
    zero_res_dist: f32,
    g_error: f32,
) -> (f32, f32) {
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if is_x86_feature_detected!("avx512f") {
            // Safety: runtime-checked `avx512f`; slices lengths validated by caller.
            return unsafe {
                x86::refine_ex1_avx512::<METRIC>(
                    c1_words,
                    cex_words,
                    rot_q_diff,
                    sum_rot_q,
                    res_norm_sq,
                    ex_scale,
                    q_res_norm_sq,
                    zero_res_dist,
                    g_error,
                )
            };
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // Safety: runtime-checked `avx2` + `fma`; slices lengths validated by caller.
            return unsafe {
                x86::refine_ex1_avx2::<METRIC>(
                    c1_words,
                    cex_words,
                    rot_q_diff,
                    sum_rot_q,
                    res_norm_sq,
                    ex_scale,
                    q_res_norm_sq,
                    zero_res_dist,
                    g_error,
                )
            };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if cfg!(target_feature = "neon") || std::arch::is_aarch64_feature_detected!("neon") {
            // Safety: checked `neon` at compile/runtime.
            return unsafe {
                aarch64::refine_ex1_neon::<METRIC>(
                    c1_words,
                    cex_words,
                    rot_q_diff,
                    sum_rot_q,
                    res_norm_sq,
                    ex_scale,
                    q_res_norm_sq,
                    zero_res_dist,
                    g_error,
                )
            };
        }
    }
    scalar::refine_ex1_scalar::<METRIC>(
        c1_words,
        cex_words,
        rot_q_diff,
        sum_rot_q,
        res_norm_sq,
        ex_scale,
        q_res_norm_sq,
        zero_res_dist,
        g_error,
    )
}

/// Score matching entries in a packed leaf (where bit `slot` in `allowed_slots` is set, or all entries
/// in `0..slot_cap` when `allowed_slots` is `None`) and append [`LeafCandidate`]s to `out`.
pub fn score_leaf_rabitq_masked(
    params: &RabitqLeafScoreParams<'_>,
    allowed_slots: Option<&[u64]>,
    out: &mut Vec<LeafCandidate>,
) {
    if params.slot_cap == 0 {
        return;
    }
    if let Some(mask) = allowed_slots {
        debug_assert!(mask.len() * 64 >= params.slot_cap);
        if mask.iter().all(|&w| w == 0) {
            return;
        }
        dispatch_score_leaf::<true>(params, mask, out);
    } else {
        dispatch_score_leaf::<false>(params, &[], out);
    }
}

#[inline]
fn dispatch_score_leaf<const MASKED: bool>(
    params: &RabitqLeafScoreParams<'_>,
    allowed_slots: &[u64],
    out: &mut Vec<LeafCandidate>,
) {
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vpopcntdq")
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
        {
            // Safety: runtime-checked AVX-512F + VPOPCNTDQ + AVX2 + FMA; slices validated by caller.
            unsafe {
                match params.metric {
                    DistanceMetric::L2Squared => {
                        x86::score_leaf_avx512::<METRIC_L2, MASKED>(params, allowed_slots, out)
                    }
                    DistanceMetric::Cosine => {
                        x86::score_leaf_avx512::<METRIC_COSINE, MASKED>(params, allowed_slots, out)
                    }
                    DistanceMetric::DotProduct => {
                        x86::score_leaf_avx512::<METRIC_DOT, MASKED>(params, allowed_slots, out)
                    }
                }
            }
            return;
        }
        if is_x86_feature_detected!("popcnt") {
            // Safety: runtime-checked POPCNT.
            unsafe {
                match params.metric {
                    DistanceMetric::L2Squared => {
                        x86::score_leaf_popcnt::<METRIC_L2, MASKED>(params, allowed_slots, out)
                    }
                    DistanceMetric::Cosine => {
                        x86::score_leaf_popcnt::<METRIC_COSINE, MASKED>(params, allowed_slots, out)
                    }
                    DistanceMetric::DotProduct => {
                        x86::score_leaf_popcnt::<METRIC_DOT, MASKED>(params, allowed_slots, out)
                    }
                }
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if cfg!(target_feature = "neon") || std::arch::is_aarch64_feature_detected!("neon") {
            // Safety: checked `neon` at compile/runtime; slices validated by caller and unaligned byte loads are used.
            unsafe {
                match params.metric {
                    DistanceMetric::L2Squared => {
                        aarch64::score_leaf_neon::<METRIC_L2, MASKED>(params, allowed_slots, out)
                    }
                    DistanceMetric::Cosine => {
                        aarch64::score_leaf_neon::<METRIC_COSINE, MASKED>(params, allowed_slots, out)
                    }
                    DistanceMetric::DotProduct => {
                        aarch64::score_leaf_neon::<METRIC_DOT, MASKED>(params, allowed_slots, out)
                    }
                }
            }
            return;
        }
    }
    match params.metric {
        DistanceMetric::L2Squared => {
            scalar::score_leaf_scalar::<METRIC_L2, MASKED>(params, allowed_slots, out)
        }
        DistanceMetric::Cosine => {
            scalar::score_leaf_scalar::<METRIC_COSINE, MASKED>(params, allowed_slots, out)
        }
        DistanceMetric::DotProduct => {
            scalar::score_leaf_scalar::<METRIC_DOT, MASKED>(params, allowed_slots, out)
        }
    }
}

/// Score a single contiguous packed RaBitQ slot record
/// `[res_norm_sq: f32 LE][scale: f32 LE][popcnt: u32 LE][code: u64 LE * words]`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn score_packed_slot_code<const METRIC: u8>(
    slot_bytes: &[u8],
    words: usize,
    q0: &[u64],
    q1: &[u64],
    q2: &[u64],
    q3: &[u64],
    vl: f32,
    delta: f32,
    sum_q: f32,
    inv_sqrt_padded_dim: f32,
    q_res_norm_sq: f32,
    zero_res_dist: f32,
) -> f32 {
    debug_assert_eq!(slot_bytes.len(), 12 + words * 8);
    let res_norm_sq = f32::from_le_bytes(slot_bytes[0..4].try_into().unwrap());
    if res_norm_sq == 0.0 && METRIC != METRIC_DOT {
        return zero_res_dist;
    }
    let scale = f32::from_le_bytes(slot_bytes[4..8].try_into().unwrap());
    if scale == 0.0 {
        return zero_res_dist;
    }
    let p_x = u32::from_le_bytes(slot_bytes[8..12].try_into().unwrap());
    let mut p0 = 0u32;
    let mut p1 = 0u32;
    let mut p2 = 0u32;
    let mut p3 = 0u32;
    let code_bytes = &slot_bytes[12..];
    for w in 0..words {
        let off = w * 8;
        let x = u64::from_le_bytes(code_bytes[off..off + 8].try_into().unwrap());
        p0 += (x & q0[w]).count_ones();
        p1 += (x & q1[w]).count_ones();
        p2 += (x & q2[w]).count_ones();
        p3 += (x & q3[w]).count_ones();
    }
    scalar::finish_rabitq_dist::<METRIC>(
        p_x,
        p0,
        p1,
        p2,
        p3,
        res_norm_sq,
        scale,
        vl,
        delta,
        sum_q,
        inv_sqrt_padded_dim,
        q_res_norm_sq,
        zero_res_dist,
    )
}

/// Score one packed 4-bit rotated slot record
/// `[res_norm_sq: f32 LE][vl: f32 LE][delta: f32 LE][nibbles: padded_dim / 2 B]`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn score_packed_4bit_slot<const METRIC: u8>(
    slot_bytes: &[u8],
    q_even: &[i8],
    q_odd: &[i8],
    delta_q: f32,
    sum_rot_q: f32,
    q_res_norm_sq: f32,
    zero_res_dist: f32,
) -> f32 {
    debug_assert_eq!(slot_bytes.len(), 12 + q_even.len());
    debug_assert_eq!(q_even.len(), q_odd.len());
    let res_norm_sq = f32::from_le_bytes(slot_bytes[0..4].try_into().unwrap());
    if res_norm_sq.is_nan() {
        return f32::NAN;
    }
    let vl = f32::from_le_bytes(slot_bytes[4..8].try_into().unwrap());
    let delta_v = f32::from_le_bytes(slot_bytes[8..12].try_into().unwrap());
    if (res_norm_sq == 0.0 && METRIC != METRIC_DOT) || delta_v == 0.0 {
        return zero_res_dist;
    }
    let nibbles = &slot_bytes[12..];
    let mut ip_i32 = 0i32;
    for ((&b, &qe), &qo) in nibbles.iter().zip(q_even.iter()).zip(q_odd.iter()) {
        ip_i32 += ((b & 0x0F) as i32) * (qe as i32) + (((b >> 4) & 0x0F) as i32) * (qo as i32);
    }
    let est_r_dot_q = vl * sum_rot_q + (delta_v * delta_q) * (ip_i32 as f32);
    match METRIC {
        METRIC_L2 => (res_norm_sq + q_res_norm_sq - 2.0 * est_r_dot_q).max(0.0),
        METRIC_COSINE => (0.5 * (res_norm_sq + q_res_norm_sq - 2.0 * est_r_dot_q)).max(0.0),
        _ => zero_res_dist - est_r_dot_q,
    }
}

/// Score a batch of `locals` inside a contiguous segment slab `slab` (`row_count * stride` bytes),
/// using AVX-512 VNNI + software prefetch when available.
#[allow(clippy::too_many_arguments)]
pub fn score_packed_4bit_batch(
    slab: &[u8],
    locals: &[u32],
    stride: usize,
    q_even: &[i8],
    q_odd: &[i8],
    delta_q: f32,
    sum_rot_q: f32,
    q_res_norm_sq: f32,
    zero_res_dist: f32,
    metric: DistanceMetric,
    out_dists: &mut [f32],
) {
    debug_assert_eq!(locals.len(), out_dists.len());
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512bw") {
            unsafe {
                match metric {
                    DistanceMetric::L2Squared => x86::score_4bit_batch_avx512vnni::<METRIC_L2>(
                        slab,
                        locals,
                        stride,
                        q_even,
                        q_odd,
                        delta_q,
                        sum_rot_q,
                        q_res_norm_sq,
                        zero_res_dist,
                        out_dists,
                    ),
                    DistanceMetric::Cosine => x86::score_4bit_batch_avx512vnni::<METRIC_COSINE>(
                        slab,
                        locals,
                        stride,
                        q_even,
                        q_odd,
                        delta_q,
                        sum_rot_q,
                        q_res_norm_sq,
                        zero_res_dist,
                        out_dists,
                    ),
                    DistanceMetric::DotProduct => x86::score_4bit_batch_avx512vnni::<METRIC_DOT>(
                        slab,
                        locals,
                        stride,
                        q_even,
                        q_odd,
                        delta_q,
                        sum_rot_q,
                        q_res_norm_sq,
                        zero_res_dist,
                        out_dists,
                    ),
                }
            }
            return;
        }
    }
    match metric {
        DistanceMetric::L2Squared => {
            for (i, &local) in locals.iter().enumerate() {
                let off = (local as usize) * stride;
                out_dists[i] = score_packed_4bit_slot::<METRIC_L2>(
                    &slab[off..off + stride],
                    q_even,
                    q_odd,
                    delta_q,
                    sum_rot_q,
                    q_res_norm_sq,
                    zero_res_dist,
                );
            }
        }
        DistanceMetric::Cosine => {
            for (i, &local) in locals.iter().enumerate() {
                let off = (local as usize) * stride;
                out_dists[i] = score_packed_4bit_slot::<METRIC_COSINE>(
                    &slab[off..off + stride],
                    q_even,
                    q_odd,
                    delta_q,
                    sum_rot_q,
                    q_res_norm_sq,
                    zero_res_dist,
                );
            }
        }
        DistanceMetric::DotProduct => {
            for (i, &local) in locals.iter().enumerate() {
                let off = (local as usize) * stride;
                out_dists[i] = score_packed_4bit_slot::<METRIC_DOT>(
                    &slab[off..off + stride],
                    q_even,
                    q_odd,
                    delta_q,
                    sum_rot_q,
                    q_res_norm_sq,
                    zero_res_dist,
                );
            }
        }
    }
}

/// Dispatch helper: vectorizes `pack_query_bits_into` via AVX-512F when supported (`num_words >= 1`).
/// Returns `Some(meta)` when handled by SIMD, or `None` to run the scalar fallback.
#[inline]
pub(crate) fn try_pack_query_bits_simd(
    rot_q: &[f32],
    planes: &mut [Vec<u64>; 4],
) -> Option<QuantizedQueryMeta> {
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if !rot_q.is_empty()
            && rot_q.len().is_multiple_of(64)
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512dq")
        {
            return Some(unsafe { x86::pack_query_bits_avx512(rot_q, planes) });
        }
    }
    None
}

/// Dispatch helper: vectorizes `pack_query_bits_from_diff_bytes_into` via AVX-512F when supported.
/// Returns `Some(meta)` when handled by SIMD, or `None` to run the scalar fallback.
#[inline]
pub(crate) fn try_pack_query_bits_diff_simd(
    rot_q: &[f32],
    rot_c_bytes: &[u8],
    rot_diff: &mut Vec<f32>,
    planes: &mut [Vec<u64>; 4],
) -> Option<QuantizedQueryMeta> {
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if !rot_q.is_empty()
            && rot_q.len().is_multiple_of(64)
            && rot_c_bytes.len() == rot_q.len() * 4
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512dq")
        {
            return Some(unsafe {
                x86::pack_query_bits_diff_avx512(rot_q, rot_c_bytes, rot_diff, planes)
            });
        }
    }
    None
}

/// Dispatch helper: vectorizes `pack_query_values_from_diff_bytes` via AVX-512F when supported.
/// Returns `Some(meta)` when handled by SIMD, or `None` to run the scalar fallback.
#[inline]
pub(crate) fn try_pack_query_values_diff_simd(
    rot_q: &[f32],
    rot_c_bytes: &[u8],
    q_values: &mut [u8],
) -> Option<QuantizedQueryMeta> {
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if !rot_q.is_empty()
            && rot_q.len().is_multiple_of(16)
            && rot_c_bytes.len() == rot_q.len() * 4
            && q_values.len() == rot_q.len()
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512dq")
        {
            return Some(unsafe {
                x86::pack_query_values_diff_avx512(rot_q, rot_c_bytes, q_values)
            });
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantizer::{
        EncodeScratch, QueryScratch, RabitqQuantizer, pack_query_bits_from_diff_bytes_into,
        pack_query_bits_into,
    };
    use izzydb_core::metric::{dot_product, l2_squared, prepare_vector};
    use rand::rngs::SmallRng;
    use rand::{Rng, SeedableRng};

    #[test]
    fn test_simd_leaf_scoring_matches_scalar_reference() {
        let mut rng = SmallRng::seed_from_u64(42);
        let dim = 128;
        let qtz = RabitqQuantizer::new(dim, 777);
        let words = qtz.num_words();

        for metric in [
            DistanceMetric::L2Squared,
            DistanceMetric::Cosine,
            DistanceMetric::DotProduct,
        ] {
            let raw_c: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
            let c = prepare_vector(&raw_c, dim, metric).unwrap();
            let raw_q: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
            let q = prepare_vector(&raw_q, dim, metric).unwrap();

            let rotated_c = qtz.rotate_new(&c);
            let rotated_c_bytes: Vec<u8> = rotated_c.iter().flat_map(|x| x.to_le_bytes()).collect();

            let n = 19usize;
            let padded_n = n.next_multiple_of(8);
            let mut scratch_enc = EncodeScratch::default();
            let mut entries = Vec::with_capacity(n);
            let mut doc_ids = vec![0u64; padded_n];
            let mut res_norm_sqs = vec![0.0f32; padded_n];
            let mut scales = vec![0.0f32; padded_n];
            let mut popcounts = vec![0u16; padded_n];
            let mut tiled_codes = vec![0u64; padded_n * words];

            for idx in 0..n {
                let doc_id = (idx as u64) * 10 + 1;
                let x = if idx == 5 {
                    c.clone()
                } else {
                    let raw_x: Vec<f32> =
                        c.iter().map(|&v| v + rng.random_range(-0.3..0.3)).collect();
                    prepare_vector(&raw_x, dim, metric).unwrap()
                };
                let mut code = vec![0u64; words];
                let (res_norm_sq, scale, popcnt) =
                    qtz.encode_into_with_popcnt(&x, &c, &mut scratch_enc, &mut code);
                doc_ids[idx] = doc_id;
                res_norm_sqs[idx] = res_norm_sq;
                scales[idx] = scale;
                popcounts[idx] = popcnt as u16;
                let tile = idx / 8;
                let lane = idx % 8;
                for (w, &word) in code.iter().enumerate() {
                    tiled_codes[(tile * words + w) * 8 + lane] = word;
                }
                entries.push((doc_id, res_norm_sq, scale, code));
            }

            let doc_ids_bytes: Vec<u8> = doc_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
            let codes_bytes: Vec<u8> = tiled_codes.iter().flat_map(|v| v.to_le_bytes()).collect();
            let pop_bytes: Vec<u8> = popcounts.iter().flat_map(|v| v.to_le_bytes()).collect();
            let res_norm_sqs_bytes: Vec<u8> =
                res_norm_sqs.iter().flat_map(|v| v.to_le_bytes()).collect();
            let scales_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();

            let mut q_scratch = QueryScratch::new(qtz.padded_dim(), words);
            qtz.rotate_into(&q, &mut q_scratch.rot_q);

            let (q_res_norm_sq, zero_res_dist, q_meta) = match metric {
                DistanceMetric::L2Squared => {
                    let d2 = l2_squared(&q, &c);
                    let meta = pack_query_bits_from_diff_bytes_into(
                        &q_scratch.rot_q,
                        &rotated_c_bytes,
                        &mut q_scratch.rot_diff,
                        &mut q_scratch.planes,
                    );
                    (d2, d2, meta)
                }
                DistanceMetric::Cosine => {
                    let d2 = l2_squared(&q, &c);
                    let zero = (1.0 - dot_product(&q, &c)).max(0.0);
                    let meta = pack_query_bits_from_diff_bytes_into(
                        &q_scratch.rot_q,
                        &rotated_c_bytes,
                        &mut q_scratch.rot_diff,
                        &mut q_scratch.planes,
                    );
                    (d2, zero, meta)
                }
                DistanceMetric::DotProduct => {
                    let zero = -dot_product(&q, &c);
                    let meta = pack_query_bits_into(&q_scratch.rot_q, &mut q_scratch.planes);
                    (0.0, zero, meta)
                }
            };

            let mut simd_out = Vec::new();
            score_leaf_rabitq(
                &RabitqLeafScoreParams {
                    slot_cap: n,
                    rabitq_words: words,
                    popcount_u32: false,
                    doc_ids_bytes: &doc_ids_bytes,
                    codes_bytes: &codes_bytes,
                    code_popcounts_bytes: &pop_bytes,
                    res_norm_sqs_bytes: &res_norm_sqs_bytes,
                    scales_bytes: &scales_bytes,
                    q0: &q_scratch.planes[0],
                    q1: &q_scratch.planes[1],
                    q2: &q_scratch.planes[2],
                    q3: &q_scratch.planes[3],
                    vl: q_meta.vl,
                    delta: q_meta.delta,
                    sum_q: q_meta.sum_q,
                    inv_sqrt_padded_dim: qtz.inv_sqrt_padded_dim(),
                    q_res_norm_sq,
                    zero_res_dist,
                    metric,
                },
                &mut simd_out,
            );

            let dot_cache = if metric == DistanceMetric::DotProduct {
                Some(qtz.prepare_dot_query(&q))
            } else {
                None
            };
            let ref_state = qtz.prepare_leaf_query(&q, &c, metric, dot_cache.as_ref());

            assert_eq!(simd_out.len(), entries.len());
            for (cand, &(doc_id, res_norm_sq, scale, ref code)) in
                simd_out.iter().zip(entries.iter())
            {
                assert_eq!(cand.doc_id, doc_id);
                let ref_dist = ref_state.estimate_distance(res_norm_sq, scale, code);
                assert!(
                    (cand.dist - ref_dist).abs() < 1e-3,
                    "metric={metric:?}, doc={doc_id}: simd={} vs ref={ref_dist}",
                    cand.dist
                );
            }
            let mut masked_out = Vec::new();
            let mask: [u64; 1] = [(1u64 << 9) | (1u64 << 13) | (1u64 << 16) | (1u64 << 18)];
            score_leaf_rabitq_masked(
                &RabitqLeafScoreParams {
                    slot_cap: n,
                    rabitq_words: words,
                    popcount_u32: false,
                    doc_ids_bytes: &doc_ids_bytes,
                    codes_bytes: &codes_bytes,
                    code_popcounts_bytes: &pop_bytes,
                    res_norm_sqs_bytes: &res_norm_sqs_bytes,
                    scales_bytes: &scales_bytes,
                    q0: &q_scratch.planes[0],
                    q1: &q_scratch.planes[1],
                    q2: &q_scratch.planes[2],
                    q3: &q_scratch.planes[3],
                    vl: q_meta.vl,
                    delta: q_meta.delta,
                    sum_q: q_meta.sum_q,
                    inv_sqrt_padded_dim: qtz.inv_sqrt_padded_dim(),
                    q_res_norm_sq,
                    zero_res_dist,
                    metric,
                },
                Some(&mask),
                &mut masked_out,
            );
            assert_eq!(masked_out.len(), 4);
            for (cand, slot) in masked_out.iter().zip([9usize, 13, 16, 18]) {
                assert_eq!(cand.doc_id, simd_out[slot].doc_id);
                assert!(
                    (cand.dist - simd_out[slot].dist).abs() < 1e-4,
                    "slot={slot}: masked={} vs unmasked={}",
                    cand.dist,
                    simd_out[slot].dist
                );
            }
        }
    }

    #[test]
    fn test_simd_leaf_scoring_multiword_mask_and_unaligned_slices() {
        let mut rng = SmallRng::seed_from_u64(99);
        let dim = 384;
        let qtz = RabitqQuantizer::new(dim, 1234);
        let words = qtz.num_words();

        let raw_c: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
        let c = prepare_vector(&raw_c, dim, DistanceMetric::Cosine).unwrap();
        let raw_q: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
        let q = prepare_vector(&raw_q, dim, DistanceMetric::Cosine).unwrap();
        let rotated_c = qtz.rotate_new(&c);
        let rotated_c_bytes: Vec<u8> = rotated_c.iter().flat_map(|x| x.to_le_bytes()).collect();

        let n = 70usize;
        let padded_n = n.next_multiple_of(8);
        let mut scratch_enc = EncodeScratch::default();
        let mut entries = Vec::with_capacity(n);
        let mut doc_ids = vec![0u64; padded_n];
        let mut res_norm_sqs = vec![0.0f32; padded_n];
        let mut scales = vec![0.0f32; padded_n];
        let mut popcounts = vec![0u16; padded_n];
        let mut tiled_codes = vec![0u64; padded_n * words];

        for idx in 0..n {
            let doc_id = (idx as u64) * 3 + 7;
            let raw_x: Vec<f32> = c.iter().map(|&v| v + rng.random_range(-0.3..0.3)).collect();
            let x = prepare_vector(&raw_x, dim, DistanceMetric::Cosine).unwrap();
            let mut code = vec![0u64; words];
            let (res_norm_sq, scale, popcnt) =
                qtz.encode_into_with_popcnt(&x, &c, &mut scratch_enc, &mut code);
            doc_ids[idx] = doc_id;
            res_norm_sqs[idx] = res_norm_sq;
            scales[idx] = scale;
            popcounts[idx] = popcnt as u16;
            let tile = idx / 8;
            let lane = idx % 8;
            for (w, &word) in code.iter().enumerate() {
                tiled_codes[(tile * words + w) * 8 + lane] = word;
            }
            entries.push((doc_id, res_norm_sq, scale, code));
        }

        let shift_bytes = |raw: Vec<u8>, shift: usize| -> Vec<u8> {
            let mut out = vec![0xA5u8; shift + raw.len() + 3];
            out[shift..shift + raw.len()].copy_from_slice(&raw);
            out
        };
        let doc_ids_buf = shift_bytes(doc_ids.iter().flat_map(|v| v.to_le_bytes()).collect(), 1);
        let codes_buf = shift_bytes(tiled_codes.iter().flat_map(|v| v.to_le_bytes()).collect(), 3);
        let pop_buf = shift_bytes(popcounts.iter().flat_map(|v| v.to_le_bytes()).collect(), 1);
        let res_buf = shift_bytes(
            res_norm_sqs.iter().flat_map(|v| v.to_le_bytes()).collect(),
            1,
        );
        let scales_buf = shift_bytes(scales.iter().flat_map(|v| v.to_le_bytes()).collect(), 2);

        let mut q_scratch = QueryScratch::new(qtz.padded_dim(), words);
        qtz.rotate_into(&q, &mut q_scratch.rot_q);
        let q_res_norm_sq = l2_squared(&q, &c);
        let zero_res_dist = (1.0 - dot_product(&q, &c)).max(0.0);
        let q_meta = pack_query_bits_from_diff_bytes_into(
            &q_scratch.rot_q,
            &rotated_c_bytes,
            &mut q_scratch.rot_diff,
            &mut q_scratch.planes,
        );

        let params = RabitqLeafScoreParams {
            slot_cap: n,
            rabitq_words: words,
            popcount_u32: false,
            doc_ids_bytes: &doc_ids_buf[1..1 + padded_n * 8],
            codes_bytes: &codes_buf[3..3 + padded_n * words * 8],
            code_popcounts_bytes: &pop_buf[1..1 + padded_n * 2],
            res_norm_sqs_bytes: &res_buf[1..1 + padded_n * 4],
            scales_bytes: &scales_buf[2..2 + padded_n * 4],
            q0: &q_scratch.planes[0],
            q1: &q_scratch.planes[1],
            q2: &q_scratch.planes[2],
            q3: &q_scratch.planes[3],
            vl: q_meta.vl,
            delta: q_meta.delta,
            sum_q: q_meta.sum_q,
            inv_sqrt_padded_dim: qtz.inv_sqrt_padded_dim(),
            q_res_norm_sq,
            zero_res_dist,
            metric: DistanceMetric::Cosine,
        };

        let mut out = Vec::new();
        score_leaf_rabitq(&params, &mut out);
        assert_eq!(out.len(), n);

        let ref_state = qtz.prepare_leaf_query(&q, &c, DistanceMetric::Cosine, None);
        for (cand, &(doc_id, res_norm_sq, scale, ref code)) in out.iter().zip(entries.iter()) {
            assert_eq!(cand.doc_id, doc_id);
            let ref_dist = ref_state.estimate_distance(res_norm_sq, scale, code);
            assert!(
                (cand.dist - ref_dist).abs() < 1e-3,
                "doc={doc_id}: simd={} vs ref={ref_dist}",
                cand.dist
            );
        }

        let kept_slots = [4usize, 7, 63, 64, 67, 69];
        let mut mask = [0u64; 2];
        for &slot in &kept_slots {
            mask[slot / 64] |= 1u64 << (slot % 64);
        }
        let mut masked_out = Vec::new();
        score_leaf_rabitq_masked(&params, Some(&mask), &mut masked_out);
        assert_eq!(masked_out.len(), kept_slots.len());
        for (cand, &slot) in masked_out.iter().zip(kept_slots.iter()) {
            assert_eq!(cand.doc_id, out[slot].doc_id);
            assert!((cand.dist - out[slot].dist).abs() < 1e-6);
        }
    }

    fn compact_row_ids_bytes(padded_slots: usize, n: usize) -> (Vec<u8>, Vec<u8>) {
        let mut runs = Vec::new();
        if n > 0 {
            runs.push((1u32, n as u16));
        }
        if padded_slots > n {
            runs.push((0u32, (padded_slots - n) as u16));
        }
        let mut runs_bytes = Vec::new();
        runs_bytes.extend_from_slice(&(runs.len() as u16).to_le_bytes());
        for (seg, cnt) in &runs {
            runs_bytes.extend_from_slice(&seg.to_le_bytes());
            runs_bytes.extend_from_slice(&cnt.to_le_bytes());
        }
        let mut locals = Vec::with_capacity(padded_slots * 2);
        for i in 0..padded_slots {
            let local = if i < n { (i * 3 + 1) as u16 } else { 0 };
            locals.extend_from_slice(&local.to_le_bytes());
        }
        (runs_bytes, locals)
    }

    fn f16_factor_bytes(values: &[f32], ceil: bool) -> (Vec<u8>, Vec<f32>) {
        use izzydb_core::simd::{f16_bits_to_f32, f32_to_f16_bits, f32_to_f16_bits_ceil};
        let mut bytes = Vec::with_capacity(values.len() * 2);
        let mut decoded = Vec::with_capacity(values.len());
        for &v in values {
            let h = if ceil {
                f32_to_f16_bits_ceil(v)
            } else {
                f32_to_f16_bits(v)
            };
            bytes.extend_from_slice(&h.to_le_bytes());
            decoded.push(f16_bits_to_f32(h));
        }
        (bytes, decoded)
    }

    #[test]
    fn test_f16_fastscan_matches_scalar() {
        use crate::quantizer::pack_query_values;
        use izzydb_core::config::RowId;
        let mut rng = SmallRng::seed_from_u64(31337);
        for dim in [64usize, 96, 128, 384] {
            let qtz = RabitqQuantizer::new(dim, 4242);
            let padded_dim = qtz.padded_dim();
            let words = qtz.num_words();
            let groups = padded_dim / 4;
            for metric in [
                DistanceMetric::L2Squared,
                DistanceMetric::Cosine,
                DistanceMetric::DotProduct,
            ] {
                let raw_c: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
                let c = prepare_vector(&raw_c, dim, metric).unwrap();
                let raw_q: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
                let q = prepare_vector(&raw_q, dim, metric).unwrap();
                let mut rot_c = Vec::new();
                qtz.rotate_into(&c, &mut rot_c);
                let mut rot_q = Vec::new();
                qtz.rotate_into(&q, &mut rot_q);

                for n in [1usize, 19, 32, 33, 70] {
                    let padded8 = n.next_multiple_of(8);
                    let blocks32 = n.div_ceil(32);
                    let mut scratch_enc = EncodeScratch::default();
                    let mut entries = Vec::with_capacity(n);
                    let mut res_norm_sqs = vec![0.0f32; padded8.max(1)];
                    let mut scales = vec![0.0f32; padded8.max(1)];
                    let mut f_errors = vec![0.0f32; padded8.max(1)];
                    let mut transposed = vec![0u8; blocks32 * groups * 16];
                    for idx in 0..n {
                        let x = if idx == 3 {
                            c.clone()
                        } else {
                            let raw_x: Vec<f32> =
                                c.iter().map(|&v| v + rng.random_range(-0.3..0.3)).collect();
                            prepare_vector(&raw_x, dim, metric).unwrap()
                        };
                        let mut code = vec![0u64; words];
                        let (res_norm_sq, scale) =
                            qtz.encode_into(&x, &c, &mut scratch_enc, &mut code);
                        res_norm_sqs[idx] = res_norm_sq;
                        scales[idx] = scale;
                        f_errors[idx] =
                            crate::error_factor_from_factors(res_norm_sq, scale, padded_dim);
                        let block = idx / 32;
                        for s in 0..groups {
                            let mut nib = 0u8;
                            for j in 0..4 {
                                let d = s * 4 + j;
                                if (code[d / 64] >> (d % 64)) & 1 != 0 {
                                    nib |= 1 << j;
                                }
                            }
                            let byte_idx = block * groups * 16 + s * 16 + (idx % 32) / 2;
                            if idx % 2 == 0 {
                                transposed[byte_idx] |= nib;
                            } else {
                                transposed[byte_idx] |= nib << 4;
                            }
                        }
                        entries.push((res_norm_sq, scale, code));
                    }
                    let (res_bytes, res_f16) = f16_factor_bytes(&res_norm_sqs, false);
                    let (scale_bytes, scale_f16) = f16_factor_bytes(&scales, false);
                    let (ferr_bytes, ferr_f16) = f16_factor_bytes(&f_errors, true);

                    let (rot_src, q_res_norm_sq, zero_res_dist) = match metric {
                        DistanceMetric::L2Squared => {
                            let rot_diff: Vec<f32> =
                                rot_q.iter().zip(rot_c.iter()).map(|(a, b)| a - b).collect();
                            let d2 = l2_squared(&q, &c);
                            (rot_diff, d2, d2)
                        }
                        DistanceMetric::Cosine => {
                            let rot_diff: Vec<f32> =
                                rot_q.iter().zip(rot_c.iter()).map(|(a, b)| a - b).collect();
                            let d2 = l2_squared(&q, &c);
                            let zero = (1.0 - dot_product(&q, &c)).max(0.0);
                            (rot_diff, d2, zero)
                        }
                        DistanceMetric::DotProduct => {
                            let zero = -dot_product(&c, &q);
                            (rot_q.clone(), 0.0, zero)
                        }
                    };
                    let g_error = match metric {
                        DistanceMetric::DotProduct => {
                            crate::query_error_factor(&rot_q, dot_product(&q, &q), padded_dim)
                        }
                        _ => crate::query_error_factor(&rot_src, q_res_norm_sq, padded_dim),
                    };
                    let mut q_values = vec![0u8; padded_dim];
                    let meta = pack_query_values(&rot_src, &mut q_values);

                    let (runs_bytes, locals_bytes) = compact_row_ids_bytes(padded8, n);
                    let params = FastscanLeafScoreParams {
                        slot_cap: n,
                        padded_dim,
                        row_ids: FastscanRowIds::CompactRuns {
                            runs_bytes: &runs_bytes,
                            locals_bytes: &locals_bytes,
                        },
                        codes_bytes: &transposed,
                        res_norm_sqs_bytes: &res_bytes,
                        scales_bytes: &scale_bytes,
                        f_errors_bytes: &ferr_bytes,
                        factors_f16: true,
                        q_values: &q_values,
                        vl: meta.vl,
                        delta: meta.delta,
                        sum_q: meta.sum_q,
                        inv_sqrt_padded_dim: qtz.inv_sqrt_padded_dim(),
                        q_res_norm_sq,
                        zero_res_dist,
                        metric,
                        g_error,
                        prune_threshold: None,
                    };
                    let mut out = Vec::new();
                    score_leaf_fastscan(&params, &mut out);
                    assert_eq!(out.len(), n, "dim={dim} metric={metric:?} n={n}");

                    let mut scalar_out = Vec::new();
                    let mut scalar_emit = |slot: u32, dist: f32, lb: f32| {
                        scalar_out.push(LeafCandidate {
                            doc_id: params.row_ids.get(slot as usize),
                            dist,
                            lower_bound: lb,
                        });
                    };
                    match metric {
                        DistanceMetric::L2Squared => {
                            scalar::score_leaf_fastscan_scalar::<METRIC_L2, false, _>(
                                &params,
                                &[],
                                &mut scalar_emit,
                            );
                        }
                        DistanceMetric::Cosine => {
                            scalar::score_leaf_fastscan_scalar::<METRIC_COSINE, false, _>(
                                &params,
                                &[],
                                &mut scalar_emit,
                            );
                        }
                        DistanceMetric::DotProduct => {
                            scalar::score_leaf_fastscan_scalar::<METRIC_DOT, false, _>(
                                &params,
                                &[],
                                &mut scalar_emit,
                            );
                        }
                    }
                    assert_eq!(scalar_out.len(), n);

                    let dot_cache = if metric == DistanceMetric::DotProduct {
                        Some(qtz.prepare_dot_query(&q))
                    } else {
                        None
                    };
                    let ref_state = qtz.prepare_leaf_query(&q, &c, metric, dot_cache.as_ref());
                    let err_scale = if metric == DistanceMetric::L2Squared { 2.0 } else { 1.0 };
                    for (i, ((cand, sc), &(res_norm_sq, scale, ref code))) in out
                        .iter()
                        .zip(scalar_out.iter())
                        .zip(entries.iter())
                        .enumerate()
                    {
                        let expected_doc = RowId::new(1, (i as u32) * 3 + 1).raw();
                        assert_eq!(cand.doc_id, expected_doc);
                        assert_eq!(sc.doc_id, expected_doc);
                        assert!((cand.dist - sc.dist).abs() < 1e-4);
                        assert!((cand.lower_bound - sc.lower_bound).abs() < 1e-4);
                        let _ = (res_norm_sq, scale);
                        let ref_dist = ref_state.estimate_distance(res_f16[i], scale_f16[i], code);
                        assert!(
                            (cand.dist - ref_dist).abs() < 5e-3,
                            "dim={dim} metric={metric:?} n={n} slot={i}: fast={} ref={ref_dist}",
                            cand.dist
                        );
                        let mut expected_lb = cand.dist - err_scale * ferr_f16[i] * g_error;
                        if metric != DistanceMetric::DotProduct {
                            expected_lb = expected_lb.max(0.0);
                        }
                        assert!(
                            (cand.lower_bound - expected_lb).abs() < 1e-3,
                            "lb mismatch dim={dim} metric={metric:?} slot={i}: {} vs {expected_lb}",
                            cand.lower_bound
                        );
                    }

                    // Masked slot-scoring returns exactly the masked slots.
                    let kept: Vec<usize> = (0..n).filter(|i| i % 3 != 1).collect();
                    let mut mask = vec![0u64; n.div_ceil(64)];
                    for &s in &kept {
                        mask[s / 64] |= 1u64 << (s % 64);
                    }
                    let mut masked_slots = Vec::new();
                    score_leaf_fastscan_slots_masked(&params, Some(&mask), &mut masked_slots);
                    assert_eq!(masked_slots.len(), kept.len());
                    for (cand, &slot) in masked_slots.iter().zip(kept.iter()) {
                        let orig = &out[slot];
                        assert_eq!(cand.slot as usize, slot);
                        assert_eq!(
                            cand.dist.to_bits(),
                            orig.dist.to_bits(),
                            "dim={dim} metric={metric:?} n={n} slot={slot}: masked={} orig={}",
                            cand.dist,
                            orig.dist
                        );
                        assert_eq!(
                            cand.lower_bound.to_bits(),
                            orig.lower_bound.to_bits(),
                            "dim={dim} metric={metric:?} n={n} slot={slot} lb"
                        );
                    }

                    // Pruning: only slots with lb <= threshold survive.
                    if n >= 32 {
                        let mut dists: Vec<f32> = out.iter().map(|cand| cand.dist).collect();
                        dists.select_nth_unstable_by(9, |a, b| a.total_cmp(b));
                        let thr = dists[9];
                        let pruned_params = FastscanLeafScoreParams {
                            prune_threshold: Some(thr),
                            ..params
                        };
                        let mut pruned = Vec::new();
                        score_leaf_fastscan(&pruned_params, &mut pruned);
                        assert!(pruned.iter().all(|cand| cand.lower_bound <= thr));
                        for cand in &pruned {
                            let slot = out
                                .iter()
                                .position(|o| o.doc_id == cand.doc_id)
                                .unwrap();
                            assert!((cand.dist - out[slot].dist).abs() < 1e-6);
                        }
                        let none_params = FastscanLeafScoreParams {
                            prune_threshold: Some(f32::NEG_INFINITY),
                            ..params
                        };
                        let mut none_out = Vec::new();
                        score_leaf_fastscan(&none_params, &mut none_out);
                        assert!(none_out.is_empty(), "below-all-bounds threshold must prune all");
                    }

                    // On x86, explicitly verify AVX-512 and AVX2 kernels match scalar.
                    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
                    {
                        unsafe {
                            if is_x86_feature_detected!("avx512f")
                                && is_x86_feature_detected!("avx512bw")
                                && is_x86_feature_detected!("avx2")
                                && is_x86_feature_detected!("ssse3")
                                && is_x86_feature_detected!("fma")
                            {
                                let mut raw_out = Vec::new();
                                let mut raw_emit = |slot: u32, dist: f32, lb: f32| {
                                    raw_out.push(LeafCandidate {
                                        doc_id: params.row_ids.get(slot as usize),
                                        dist,
                                        lower_bound: lb,
                                    });
                                };
                                match metric {
                                    DistanceMetric::L2Squared => {
                                        x86::score_leaf_fastscan_avx512::<METRIC_L2, false, _>(
                                            &params, &[], &mut raw_emit,
                                        );
                                    }
                                    DistanceMetric::Cosine => {
                                        x86::score_leaf_fastscan_avx512::<METRIC_COSINE, false, _>(
                                            &params, &[], &mut raw_emit,
                                        );
                                    }
                                    DistanceMetric::DotProduct => {
                                        x86::score_leaf_fastscan_avx512::<METRIC_DOT, false, _>(
                                            &params, &[], &mut raw_emit,
                                        );
                                    }
                                }
                                assert_eq!(raw_out.len(), scalar_out.len());
                                for (a, b) in raw_out.iter().zip(scalar_out.iter()) {
                                    assert_eq!(a.doc_id, b.doc_id);
                                    assert!((a.dist - b.dist).abs() < 1e-4);
                                    assert!((a.lower_bound - b.lower_bound).abs() < 1e-4);
                                }
                            }
                            if is_x86_feature_detected!("avx2")
                                && is_x86_feature_detected!("ssse3")
                                && is_x86_feature_detected!("fma")
                                && is_x86_feature_detected!("f16c")
                            {
                                let mut raw_out = Vec::new();
                                let mut raw_emit = |slot: u32, dist: f32, lb: f32| {
                                    raw_out.push(LeafCandidate {
                                        doc_id: params.row_ids.get(slot as usize),
                                        dist,
                                        lower_bound: lb,
                                    });
                                };
                                match metric {
                                    DistanceMetric::L2Squared => x86::score_leaf_fastscan_avx2::<METRIC_L2, false, _>(&params, &[], &mut raw_emit),
                                    DistanceMetric::Cosine => x86::score_leaf_fastscan_avx2::<METRIC_COSINE, false, _>(&params, &[], &mut raw_emit),
                                    DistanceMetric::DotProduct => x86::score_leaf_fastscan_avx2::<METRIC_DOT, false, _>(&params, &[], &mut raw_emit),
                                }
                                assert_eq!(raw_out.len(), scalar_out.len());
                                for (a, b) in raw_out.iter().zip(scalar_out.iter()) {
                                    assert_eq!(a.doc_id, b.doc_id);
                                    assert!((a.dist - b.dist).abs() < 1e-4);
                                    assert!((a.lower_bound - b.lower_bound).abs() < 1e-4);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_ex1_refinement_simd_matches_scalar() {
        let mut rng = SmallRng::seed_from_u64(2027);
        for padded_dim in [64usize, 128, 512] {
            let words = padded_dim / 64;
            for metric in [
                DistanceMetric::L2Squared,
                DistanceMetric::Cosine,
                DistanceMetric::DotProduct,
            ] {
                for trial in 0..16 {
                    let c1: Vec<u64> = (0..words).map(|_| rng.random::<u64>()).collect();
                    let cex: Vec<u64> = (0..words).map(|_| rng.random::<u64>()).collect();
                    let rot_diff: Vec<f32> = (0..padded_dim)
                        .map(|_| rng.random_range(-1.5f32..1.5f32))
                        .collect();
                    let sum_rot_q: f32 = rot_diff.iter().sum();
                    let res_norm_sq = 0.25 + trial as f32 * 0.05;
                    let ex_scale = 0.5 + (trial % 7) as f32 * 0.1;
                    let q_res_norm_sq = 1.0 + trial as f32 * 0.02;
                    let zero_res_dist = 0.75;
                    let g_error = 0.9;
                    let got = refine_ex1_candidate(
                        &c1,
                        &cex,
                        &rot_diff,
                        sum_rot_q,
                        res_norm_sq,
                        ex_scale,
                        q_res_norm_sq,
                        zero_res_dist,
                        g_error,
                        metric,
                    );
                    let expected = match metric {
                        DistanceMetric::L2Squared => scalar::refine_ex1_scalar::<METRIC_L2>(
                            &c1,
                            &cex,
                            &rot_diff,
                            sum_rot_q,
                            res_norm_sq,
                            ex_scale,
                            q_res_norm_sq,
                            zero_res_dist,
                            g_error,
                        ),
                        DistanceMetric::Cosine => scalar::refine_ex1_scalar::<METRIC_COSINE>(
                            &c1,
                            &cex,
                            &rot_diff,
                            sum_rot_q,
                            res_norm_sq,
                            ex_scale,
                            q_res_norm_sq,
                            zero_res_dist,
                            g_error,
                        ),
                        DistanceMetric::DotProduct => scalar::refine_ex1_scalar::<METRIC_DOT>(
                            &c1,
                            &cex,
                            &rot_diff,
                            sum_rot_q,
                            res_norm_sq,
                            ex_scale,
                            q_res_norm_sq,
                            zero_res_dist,
                            g_error,
                        ),
                    };
                    assert!(
                        (got.0 - expected.0).abs() < 1e-3,
                        "dim={padded_dim} metric={metric:?} dist {} vs {}",
                        got.0,
                        expected.0
                    );
                    assert!(
                        (got.1 - expected.1).abs() < 1e-3,
                        "dim={padded_dim} metric={metric:?} lb {} vs {}",
                        got.1,
                        expected.1
                    );
                }
            }
        }
    }

    fn encode_factor_array(values: &[f32], factors_f16: bool) -> (Vec<u8>, Vec<f32>) {
        use izzydb_core::simd::{f16_bits_to_f32, f32_to_f16_bits};
        if factors_f16 {
            let mut bytes = Vec::with_capacity(values.len() * 2);
            let mut decoded = Vec::with_capacity(values.len());
            for &value in values {
                let bits = f32_to_f16_bits(value);
                bytes.extend_from_slice(&bits.to_le_bytes());
                decoded.push(f16_bits_to_f32(bits));
            }
            (bytes, decoded)
        } else {
            let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            (bytes, values.to_vec())
        }
    }

    fn pack_transposed_c1(
        codes_bytes: &mut [u8],
        padded_dim: usize,
        slot: usize,
        words: &[u64],
    ) {
        let groups = padded_dim / 4;
        let block = slot / 32;
        let lane = slot % 32;
        let byte_in_block = (lane / 2) & 15;
        for s in 0..groups {
            let mut nib = 0u8;
            for j in 0..4 {
                let d = s * 4 + j;
                if (words[d / 64] >> (d % 64)) & 1 != 0 {
                    nib |= 1 << j;
                }
            }
            let idx = block * groups * 16 + s * 16 + byte_in_block;
            if lane & 1 == 0 {
                codes_bytes[idx] |= nib;
            } else {
                codes_bytes[idx] |= nib << 4;
            }
        }
    }

    fn unpack_transposed_c1_reference(
        codes_bytes: &[u8],
        padded_dim: usize,
        slot: usize,
        out: &mut [u64],
    ) {
        out.fill(0);
        let groups = padded_dim / 4;
        let block = slot / 32;
        let lane = slot % 32;
        let byte_in_block = (lane / 2) & 15;
        let shift = if lane & 1 == 0 { 0u8 } else { 4u8 };
        let base = block * groups * 16;
        for s in 0..groups {
            let mut nib =
                (codes_bytes[base + s * 16 + byte_in_block] >> shift) & 0x0F;
            while nib != 0 {
                let j = nib.trailing_zeros() as usize;
                nib &= nib - 1;
                let d = s * 4 + j;
                out[d / 64] |= 1u64 << (d % 64);
            }
        }
    }

    fn unpack_ex_reference(
        ex_codes_bytes: &[u8],
        rabitq_words: usize,
        slot: usize,
        out: &mut [u64],
    ) {
        let base = slot * rabitq_words * 8;
        let src = &ex_codes_bytes[base..base + rabitq_words * 8];
        for (dst, chunk) in out.iter_mut().zip(src.as_chunks::<8>().0) {
            *dst = u64::from_le_bytes(*chunk);
        }
    }

    fn fastscan_ex1_reference(
        params: &FastscanEx1RefineParams<'_>,
        slot_hits: &[FastscanSlotCandidate],
        mut refine: impl FnMut(&[u64], &[u64], f32, f32) -> (f32, f32),
    ) -> (Vec<LeafCandidate>, usize) {
        let words = params.rabitq_words;
        let mut c1_buf = vec![0u64; words];
        let mut ex_buf = vec![0u64; words];
        let mut out = Vec::new();
        let mut refined = 0usize;
        for hit in slot_hits {
            let slot = hit.slot as usize;
            let res_norm_sq = super::scalar::read_factor_at(
                params.res_norm_sqs_bytes,
                params.factors_f16,
                slot,
            );
            let (dist, lb) = if res_norm_sq <= 0.0 {
                (params.zero_res_dist, params.zero_res_dist)
            } else {
                let ex_scale = super::scalar::read_factor_at(
                    params.ex_scales_bytes,
                    params.factors_f16,
                    slot,
                );
                if ex_scale <= 0.0 {
                    (hit.dist, hit.lower_bound)
                } else {
                    refined += 1;
                    unpack_transposed_c1_reference(
                        params.codes_bytes,
                        params.padded_dim,
                        slot,
                        &mut c1_buf,
                    );
                    unpack_ex_reference(
                        params.ex_codes_bytes,
                        words,
                        slot,
                        &mut ex_buf,
                    );
                    refine(&c1_buf, &ex_buf, res_norm_sq, ex_scale)
                }
            };
            if let Some(threshold) = params.prune_threshold
                && lb > threshold
            {
                continue;
            }
            out.push(LeafCandidate {
                doc_id: params.row_ids.get(slot),
                dist,
                lower_bound: lb,
            });
        }
        (out, refined)
    }

    fn assert_candidates_bitwise_eq(got: &[LeafCandidate], expected: &[LeafCandidate], ctx: &str) {
        assert_eq!(got.len(), expected.len(), "{ctx}: candidate count");
        for (i, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
            assert_eq!(a.doc_id, b.doc_id, "{ctx}: slot {i} doc_id");
            assert_eq!(
                a.dist.to_bits(),
                b.dist.to_bits(),
                "{ctx}: slot {i} dist {} vs {}",
                a.dist,
                b.dist
            );
            assert_eq!(
                a.lower_bound.to_bits(),
                b.lower_bound.to_bits(),
                "{ctx}: slot {i} lower_bound {} vs {}",
                a.lower_bound,
                b.lower_bound
            );
        }
    }

    #[test]
    fn test_refine_ex1_fastscan_slots_matches_reference() {
        let mut rng = SmallRng::seed_from_u64(0xE1F5_CA11);
        for padded_dim in [64usize, 128, 256] {
            let words = padded_dim / 64;
            let groups = padded_dim / 4;
            let n = 70usize;
            let padded_slots = n.next_multiple_of(8);
            let blocks = n.div_ceil(32);
            let row_ids_bytes: Vec<u8> = (0..padded_slots)
                .flat_map(|slot| ((slot as u64) * 7 + 11).to_le_bytes())
                .collect();
            let row_ids = FastscanRowIds::RawU64(&row_ids_bytes);

            for metric in [
                DistanceMetric::L2Squared,
                DistanceMetric::Cosine,
                DistanceMetric::DotProduct,
            ] {
                let rot_q_diff: Vec<f32> = (0..padded_dim)
                    .map(|_| rng.random_range(-1.5f32..1.5f32))
                    .collect();
                let sum_rot_q: f32 = rot_q_diff.iter().sum();
                let q_res_norm_sq = 1.31f32;
                let zero_res_dist = 0.73f32;
                let g_error = 0.91f32;

                let mut codes_bytes = vec![0u8; blocks * groups * 16];
                let mut ex_codes_bytes = vec![0u8; padded_slots * words * 8];
                for slot in 0..n {
                    let c1: Vec<u64> = (0..words).map(|_| rng.random()).collect();
                    let ex: Vec<u64> = (0..words).map(|_| rng.random()).collect();
                    pack_transposed_c1(&mut codes_bytes, padded_dim, slot, &c1);
                    let base = slot * words * 8;
                    for (w, &word) in ex.iter().enumerate() {
                        ex_codes_bytes[base + w * 8..base + (w + 1) * 8]
                            .copy_from_slice(&word.to_le_bytes());
                    }
                }

                let mut res_values: Vec<f32> = (0..padded_slots)
                    .map(|_| rng.random_range(0.2f32..2.5f32))
                    .collect();
                let mut ex_values: Vec<f32> = (0..padded_slots)
                    .map(|_| rng.random_range(0.1f32..2.0f32))
                    .collect();
                res_values[3] = 0.0;
                ex_values[7] = 0.0;
                res_values[11] = 0.0;
                ex_values[11] = 0.0;

                let slot_hits: Vec<FastscanSlotCandidate> = (0..n)
                    .map(|slot| {
                        let dist = rng.random_range(-0.5f32..5.0f32);
                        let lower_bound = dist - rng.random_range(-0.2f32..1.0f32);
                        FastscanSlotCandidate {
                            slot: slot as u32,
                            dist,
                            lower_bound,
                        }
                    })
                    .collect();

                for factors_f16 in [false, true] {
                    let (res_bytes, _) = encode_factor_array(&res_values, factors_f16);
                    let (ex_bytes, _) = encode_factor_array(&ex_values, factors_f16);
                    let params = FastscanEx1RefineParams {
                        padded_dim,
                        rabitq_words: words,
                        row_ids,
                        codes_bytes: &codes_bytes,
                        ex_codes_bytes: &ex_codes_bytes,
                        res_norm_sqs_bytes: &res_bytes,
                        ex_scales_bytes: &ex_bytes,
                        factors_f16,
                        rot_q_diff: &rot_q_diff,
                        sum_rot_q,
                        q_res_norm_sq,
                        zero_res_dist,
                        g_error,
                        metric,
                        prune_threshold: None,
                    };
                    let (expected, expected_refined) =
                        fastscan_ex1_reference(&params, &slot_hits, |c1, cex, res, ex| {
                            refine_ex1_candidate(
                                c1,
                                cex,
                                &rot_q_diff,
                                sum_rot_q,
                                res,
                                ex,
                                q_res_norm_sq,
                                zero_res_dist,
                                g_error,
                                metric,
                            )
                        });
                    assert_eq!(expected.len(), n);
                    assert_eq!(expected_refined, n - 3);
                    assert_eq!(
                        expected[3].dist.to_bits(),
                        zero_res_dist.to_bits(),
                        "dim={padded_dim} metric={metric:?} f16={factors_f16} res zero branch"
                    );
                    assert_eq!(
                        expected[7].dist.to_bits(),
                        slot_hits[7].dist.to_bits(),
                        "dim={padded_dim} metric={metric:?} f16={factors_f16} ex zero branch"
                    );
                    assert_eq!(
                        expected[11].dist.to_bits(),
                        zero_res_dist.to_bits(),
                        "dim={padded_dim} metric={metric:?} f16={factors_f16} both zero branch"
                    );

                    let mut got = Vec::new();
                    let mut refined_count = 0usize;
                    refine_ex1_fastscan_slots(
                        &params,
                        &slot_hits,
                        &mut got,
                        Some(&mut refined_count),
                    );
                    let ctx = format!(
                        "dim={padded_dim} metric={metric:?} f16={factors_f16} no-prune"
                    );
                    assert_candidates_bitwise_eq(&got, &expected, &ctx);
                    assert_eq!(refined_count, expected_refined, "{ctx}: refined count");

                    let mut lbs: Vec<f32> = expected.iter().map(|c| c.lower_bound).collect();
                    lbs.sort_unstable_by(|a, b| a.total_cmp(b));
                    let threshold = lbs[lbs.len() / 2];
                    let pruned_params = FastscanEx1RefineParams {
                        prune_threshold: Some(threshold),
                        ..params
                    };
                    let expected_pruned = expected
                        .iter()
                        .copied()
                        .filter(|c| c.lower_bound <= threshold)
                        .collect::<Vec<_>>();
                    assert!(expected_pruned.len() < expected.len());
                    assert!(!expected_pruned.is_empty());
                    let mut pruned_out = Vec::new();
                    let mut pruned_refined = 0usize;
                    refine_ex1_fastscan_slots(
                        &pruned_params,
                        &slot_hits,
                        &mut pruned_out,
                        Some(&mut pruned_refined),
                    );
                    let ctx = format!(
                        "dim={padded_dim} metric={metric:?} f16={factors_f16} pruned"
                    );
                    assert_candidates_bitwise_eq(&pruned_out, &expected_pruned, &ctx);
                    assert_eq!(
                        pruned_refined, expected_refined,
                        "{ctx}: refined count before pruning"
                    );
                }
            }
        }
    }
}
