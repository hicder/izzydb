use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

use izzydb_core::config::DistanceMetric;
use izzydb_core::metric::{dot_product, l2_squared, search_distance};

/// Number of randomized sign-flip + Walsh-Hadamard rounds used to approximate
/// a Haar-uniform orthogonal rotation in O(D log D) time.
const ROTATION_ROUNDS: usize = 3;

/// Quantized RaBitQ posting-list entry.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedEntry {
    /// Squared Euclidean norm of the residual `||x - c||_2^2`.
    pub res_norm_sq: f32,
    /// Precomputed scale `||x - c||_2 / <o_bar, o_rot>` (or `0.0` when residual norm is `0.0`).
    pub scale: f32,
    /// Theoretical RaBitQ distance error factor `f_error` (see [`error_factor_from_factors`]).
    pub f_error: f32,
    /// Packed 1-bit RaBitQ code (`padded_dim / 64` `u64` words).
    pub code: Vec<u64>,
}

/// Confidence multiplier applied **once** to the theoretical RaBitQ error factors so that
/// `est_dist - f_error * g_error` is a valid lower bound for >= 99% of entries.
///
/// It is folded into the per-entry factor ([`error_factor_from_factors`], which is what
/// Fastscan leaf format v4 persists per slot) and deliberately *not* repeated in
/// [`query_error_factor`]: the lower-bound error term is `f_error * g_error` (times the
/// metric scale), so applying the confidence on both sides would square it (the previous
/// `15.0 * 15.0 = 225x` inflation made pruning useless).
///
/// Calibration note: with [`query_error_factor`] returning the plain query-residual norm
/// `||q - c||` (the query itself is 4-bit quantized during estimation, so no second
/// `sqrt(1 - o^2) / (o * sqrt(padded_dim - 1))` factor belongs on the query side — that
/// factor shrank the bound by an extra `1/sqrt(padded_dim - 1)` and made any fixed
/// confidence unsound at large dims), the required multiplier is dimension-independent.
/// Measured over dims {64, 96, 128, 768, 1536} x all three metrics (1200 clustered
/// trials per cell, folding in 4-bit query-plane quantization error), the 99th
/// percentile of `|est - exact| / (f_raw * g)` ranges 2.40-2.94 with no trend in dim
/// (the one-sided/signed 99th percentile is ~2.5: at 2.5 aggregate coverage was 99.28%
/// with a worst cell at 592/600, too close to the threshold for per-cell assertions).
/// `3.0` sits above the signed 99th percentile with margin — observed coverage
/// 1194-1200/1200 per cell — while remaining dimension-independent.
/// Coverage is asserted by `test_f_error_lower_bound_coverage`.
pub const RABITQ_ERROR_CONFIDENCE: f32 = 3.0;

/// Per-entry RaBitQ error factor derived from stored factors alone:
///
/// ```text
/// o_bar_dot_o = ||x - c|| / scale                       (clamped to [0, 1])
/// f_error     = ||x - c|| * sqrt(1 - o_bar_dot_o^2)
///               / (o_bar_dot_o * sqrt(padded_dim - 1)) * RABITQ_ERROR_CONFIDENCE
/// ```
///
/// Returns `0.0` for zero residuals. This is exact given `(res_norm_sq, scale)`, so leaves do
/// not need to persist a separate `f_error` array.
pub fn error_factor_from_factors(res_norm_sq: f32, scale: f32, padded_dim: usize) -> f32 {
    if res_norm_sq <= 0.0 || scale <= 0.0 || padded_dim < 2 {
        return 0.0;
    }
    let norm = res_norm_sq.sqrt();
    let o = (norm / scale).clamp(0.0, 1.0);
    if o >= 1.0 || o <= 0.0 {
        return 0.0;
    }
    let denom = (padded_dim - 1) as f32;
    norm * (1.0 - o * o).max(0.0).sqrt() / (o * denom.sqrt()) * RABITQ_ERROR_CONFIDENCE
}

/// Per-query RaBitQ error factor `g_error`: the norm of the (rotated) query residual,
/// `||q - c||` (`||q||` for `DotProduct`), i.e. `res_norm_sq.sqrt()`.
///
/// The query is 4-bit quantized during estimation, so the query side carries no
/// direction-error factor of its own: the estimator error is bounded by
/// `f_error * ||q - c||` where the entry side ([`error_factor_from_factors`]) supplies
/// `||x - c|| * sqrt(1 - o^2) / (o * sqrt(padded_dim - 1))` — the `1/sqrt(padded_dim - 1)`
/// dimension scale belongs there exactly once. Applying it on both sides (the previous
/// form) made `f * g` scale as `1/(padded_dim - 1)` instead of `1/sqrt(padded_dim - 1)`
/// and silently under-covered at large dims.
///
/// `rot_res`/`padded_dim` are retained for call-site compatibility and ignored.
/// No confidence multiplier here: [`RABITQ_ERROR_CONFIDENCE`] is applied once on the
/// per-entry (`f_error`) side, so the product `f_error * g_error` stays calibrated.
pub fn query_error_factor(_rot_res: &[f32], res_norm_sq: f32, _padded_dim: usize) -> f32 {
    if res_norm_sq <= 0.0 {
        return 0.0;
    }
    res_norm_sq.sqrt()
}

/// Confidence multiplier applied to the 2-bit extended RaBitQ error bound
/// ([`ex1_error_factor`]) so `est_dist - err_scale * ex_f_error * g_error` is a valid
/// lower bound for `>= 99%` of entries across dims `{64, 96, 128, 768}` and metrics
/// `{L2Squared, Cosine, DotProduct}`.
///
/// The bound is calibrated by `test_ex1_f_error_lower_bound_coverage` in this module.
pub const RABITQ_EX1_ERROR_CONFIDENCE: f32 = 3.0;

/// Per-entry 2-bit extended RaBitQ error factor derived from stored factors and codes:
///
/// ```text
/// o_2       = ||x - c|| / (ex_scale * sqrt(x_bar_norm_sq))   (clamped to [0, 1])
/// ex_f_error = ||x - c|| * sqrt(1 - o_2^2) / (o_2 * sqrt(padded_dim - 1))
///              * RABITQ_EX1_ERROR_CONFIDENCE
/// ```
///
/// `xbar_norm_sq = 9 * padded_dim - 8 * popcnt(c_1 ^ c_ex)` is exact from the two codes,
/// so no extra bytes need to be persisted per slot. Returns `0.0` for zero residuals.
pub fn ex1_error_factor(
    res_norm_sq: f32,
    ex_scale: f32,
    xbar_norm_sq: u32,
    padded_dim: usize,
) -> f32 {
    if res_norm_sq <= 0.0 || ex_scale <= 0.0 || xbar_norm_sq == 0 || padded_dim < 2 {
        return 0.0;
    }
    let norm = res_norm_sq.sqrt();
    let denom = ex_scale * (xbar_norm_sq as f32).sqrt();
    if denom <= 0.0 {
        return 0.0;
    }
    let o_2 = (norm / denom).clamp(0.0, 1.0);
    if o_2 <= 0.0 {
        return 0.0;
    }
    let denom = (padded_dim - 1) as f32;
    norm * (1.0 - o_2 * o_2).max(0.0).sqrt() / (o_2 * denom.sqrt())
        * RABITQ_EX1_ERROR_CONFIDENCE
}

/// Reusable scratch buffers for zero-allocation RaBitQ encoding.
#[derive(Debug, Clone, Default)]
pub struct EncodeScratch {
    residual: Vec<f32>,
    rotated: Vec<f32>,
}

/// Metadata returned when quantizing a rotated query vector into 4 bit-planes.
#[derive(Debug, Clone, Copy)]
pub struct QuantizedQueryMeta {
    pub vl: f32,
    pub delta: f32,
    pub sum_q: f32,
}

/// Reusable scratch buffers for zero-allocation query preparation across leaves in a beam.
///
/// Holds the rotated query, optional rotated residual, legacy query bit-planes, v5
/// Fastscan query values, and leaf-centroid decode buffers so leaf scoring does not
/// allocate per probed leaf.
///
/// ```text
/// let mut scratch = QueryScratch::new(quantizer.padded_dim(), quantizer.num_words());
/// quantizer.rotate_into(query, &mut scratch.rot_q);
/// ```
#[derive(Debug, Clone)]
pub struct QueryScratch {
    /// Rotated query vector `P^{-1}(q)` (`padded_dim` values).
    pub rot_q: Vec<f32>,
    /// Rotated query residual `rot_q - rot_c` buffer (`padded_dim` values).
    pub rot_diff: Vec<f32>,
    /// Four 4-bit query bit-planes for the legacy/popcount routing-style query kernels.
    pub planes: [Vec<u64>; 4],
    /// Quantized 4-bit query coordinate values (`0..=15`) for Fastscan leaf format v5:
    /// `q_values[j]` is the quantized rotated query coordinate later folded by the
    /// transposed-nibble LUT kernels (`vl + delta * q_values[j]` approximates it).
    pub q_values: Vec<u8>,
    /// Scratch buffer for decoding the current leaf centroid to `f32`.
    pub centroid_f32: Vec<f32>,
    /// Scratch buffer for decoding the current leaf rotated centroid to `f32`.
    pub rotated_centroid_f32: Vec<f32>,
}

impl QueryScratch {
    pub fn new(padded_dim: usize, num_words: usize) -> Self {
        Self {
            rot_q: Vec::with_capacity(padded_dim),
            rot_diff: vec![0.0f32; padded_dim],
            planes: std::array::from_fn(|_| vec![0u64; num_words]),
            q_values: vec![0u8; padded_dim],
            centroid_f32: Vec::with_capacity(padded_dim),
            rotated_centroid_f32: Vec::with_capacity(padded_dim),
        }
    }
}

/// Quantize rotated query coordinates into 4-bit values (`0..=15`) plus scale metadata,
/// mirroring [`pack_query_bits_into`] (same `vl`/`delta`/`sum_q` definitions) but retaining
/// the per-dimension values for Fastscan v4 LUT scoring.
///
/// ```text
/// let meta = pack_query_values(&rot_diff, &mut scratch.q_values);
/// let approx_j = meta.vl + meta.delta * scratch.q_values[j] as f32;
/// ```
pub fn pack_query_values(rot: &[f32], q_values: &mut [u8]) -> QuantizedQueryMeta {
    debug_assert_eq!(rot.len(), q_values.len());
    let mut v_min = f32::INFINITY;
    let mut v_max = f32::NEG_INFINITY;
    let mut sum_q = 0.0f64;
    for &val in rot {
        if val < v_min {
            v_min = val;
        }
        if val > v_max {
            v_max = val;
        }
        sum_q += val as f64;
    }
    if rot.is_empty() {
        return QuantizedQueryMeta {
            vl: 0.0,
            delta: 0.0,
            sum_q: 0.0,
        };
    }
    let span = v_max - v_min;
    if span <= 1e-12 {
        q_values.fill(0);
        return QuantizedQueryMeta {
            vl: v_min,
            delta: 0.0,
            sum_q: sum_q as f32,
        };
    }
    let delta = span / 15.0;
    let inv_delta = 15.0 / span;
    for (dst, &val) in q_values.iter_mut().zip(rot.iter()) {
        *dst = ((val - v_min) * inv_delta).round().clamp(0.0, 15.0) as u8;
    }
    QuantizedQueryMeta {
        vl: v_min,
        delta,
        sum_q: sum_q as f32,
    }
}

/// Quantize `rot_q - rot_c` into 4-bit values (`0..=15`) plus scale metadata without
/// materializing the rotated difference vector.
///
/// `rot_c_bytes` is the little-endian `f32` pre-rotated centroid; the result is identical to
/// computing `rot_diff = rot_q - rot_c` and calling [`pack_query_values`].
///
/// ```text
/// let meta = pack_query_values_from_diff_bytes(
///     &scratch.rot_q,
///     leaf.rotated_centroid_bytes,
///     &mut scratch.q_values,
/// );
/// ```
pub fn pack_query_values_from_diff_bytes(
    rot_q: &[f32],
    rot_c_bytes: &[u8],
    q_values: &mut [u8],
) -> QuantizedQueryMeta {
    debug_assert_eq!(rot_q.len(), q_values.len());
    debug_assert_eq!(rot_q.len() * 4, rot_c_bytes.len());
    if rot_q.is_empty() {
        return QuantizedQueryMeta {
            vl: 0.0,
            delta: 0.0,
            sum_q: 0.0,
        };
    }
    if let Some(meta) =
        crate::simd::try_pack_query_values_diff_simd(rot_q, rot_c_bytes, q_values)
    {
        return meta;
    }
    pack_query_values_from_diff_bytes_scalar(rot_q, rot_c_bytes, q_values)
}

/// Quantize `rot_q - rot_c` (both `f32` slices) into 4-bit values (`0..=15`) plus scale
/// metadata without requiring a pre-encoded byte buffer.
pub fn pack_query_values_from_diff_f32(
    rot_q: &[f32],
    rot_c: &[f32],
    q_values: &mut [u8],
) -> QuantizedQueryMeta {
    debug_assert_eq!(rot_q.len(), rot_c.len());
    debug_assert_eq!(rot_q.len(), q_values.len());
    #[cfg(target_endian = "little")]
    {
        pack_query_values_from_diff_bytes(rot_q, bytemuck::cast_slice(rot_c), q_values)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let bytes: Vec<u8> = rot_c.iter().flat_map(|x| x.to_le_bytes()).collect();
        pack_query_values_from_diff_bytes(rot_q, &bytes, q_values)
    }
}

fn pack_query_values_from_diff_bytes_scalar(
    rot_q: &[f32],
    rot_c_bytes: &[u8],
    q_values: &mut [u8],
) -> QuantizedQueryMeta {
    debug_assert_eq!(rot_q.len(), q_values.len());
    debug_assert_eq!(rot_q.len() * 4, rot_c_bytes.len());
    let mut v_min = f32::INFINITY;
    let mut v_max = f32::NEG_INFINITY;
    let mut sum_q = 0.0f64;
    for (&q, chunk) in rot_q.iter().zip(rot_c_bytes.as_chunks::<4>().0) {
        let val = q - f32::from_le_bytes(*chunk);
        if val < v_min {
            v_min = val;
        }
        if val > v_max {
            v_max = val;
        }
        sum_q += val as f64;
    }
    if rot_q.is_empty() {
        return QuantizedQueryMeta {
            vl: 0.0,
            delta: 0.0,
            sum_q: 0.0,
        };
    }
    let span = v_max - v_min;
    if span <= 1e-12 {
        q_values.fill(0);
        return QuantizedQueryMeta {
            vl: v_min,
            delta: 0.0,
            sum_q: sum_q as f32,
        };
    }
    let delta = span / 15.0;
    let inv_delta = 15.0 / span;
    for (dst, (&q, chunk)) in q_values
        .iter_mut()
        .zip(rot_q.iter().zip(rot_c_bytes.as_chunks::<4>().0))
    {
        let val = q - f32::from_le_bytes(*chunk);
        *dst = ((val - v_min) * inv_delta).round().clamp(0.0, 15.0) as u8;
    }
    QuantizedQueryMeta {
        vl: v_min,
        delta,
        sum_q: sum_q as f32,
    }
}

/// 1-bit RaBitQ quantizer using a deterministic randomized Fast Walsh-Hadamard Transform.
#[derive(Debug, Clone)]
pub struct RabitqQuantizer {
    dim: usize,
    padded_dim: usize,
    num_words: usize,
    inv_sqrt_padded_dim: f32,
    signs: [Vec<f32>; ROTATION_ROUNDS],
}

impl RabitqQuantizer {
    /// Construct a quantizer for vectors of dimension `dim` using `seed` to derive
    /// the deterministic random orthogonal transform `P`.
    pub fn new(dim: usize, seed: u64) -> Self {
        let padded_dim = dim.next_power_of_two().max(64);
        let num_words = padded_dim / 64;
        let inv_sqrt_padded_dim = 1.0 / (padded_dim as f32).sqrt();

        let mut rng = SmallRng::seed_from_u64(seed);
        let signs = std::array::from_fn(|_| {
            (0..padded_dim)
                .map(|_| if rng.random_bool(0.5) { 1.0f32 } else { -1.0f32 })
                .collect()
        });

        Self {
            dim,
            padded_dim,
            num_words,
            inv_sqrt_padded_dim,
            signs,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn padded_dim(&self) -> usize {
        self.padded_dim
    }

    pub fn num_words(&self) -> usize {
        self.num_words
    }

    pub fn inv_sqrt_padded_dim(&self) -> f32 {
        self.inv_sqrt_padded_dim
    }

    /// Apply `P^{-1}` (3 rounds of random sign-flip + normalized FWHT) to `input`,
    /// zero-padding from `dim` to `padded_dim`.
    pub fn rotate_into(&self, input: &[f32], out: &mut Vec<f32>) {
        debug_assert_eq!(input.len(), self.dim);
        out.clear();
        out.extend_from_slice(input);
        out.resize(self.padded_dim, 0.0);

        for sign_vec in &self.signs {
            for (x, &s) in out.iter_mut().zip(sign_vec.iter()) {
                *x *= s;
            }
            fwht_in_place(out, self.inv_sqrt_padded_dim);
        }
    }

    /// Convenience helper returning `P^{-1}(input)` as a new `Vec<f32>`.
    pub fn rotate_new(&self, input: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.padded_dim);
        self.rotate_into(input, &mut out);
        out
    }

    /// Quantize `vec` relative to its leaf `centroid`, writing the packed words into `code_out`
    /// and returning `(res_norm_sq, scale)` without heap allocations.
    pub fn encode_into(
        &self,
        vec: &[f32],
        centroid: &[f32],
        scratch: &mut EncodeScratch,
        code_out: &mut [u64],
    ) -> (f32, f32) {
        let (res_norm_sq, scale, _) = self.encode_into_with_popcnt(vec, centroid, scratch, code_out);
        (res_norm_sq, scale)
    }

    /// Quantize `vec` relative to its leaf `centroid`, writing packed words into `code_out`
    /// and returning `(res_norm_sq, scale, code_popcount)` without heap allocations.
    pub fn encode_into_with_popcnt(
        &self,
        vec: &[f32],
        centroid: &[f32],
        scratch: &mut EncodeScratch,
        code_out: &mut [u64],
    ) -> (f32, f32, u32) {
        debug_assert_eq!(vec.len(), self.dim);
        debug_assert_eq!(centroid.len(), self.dim);
        debug_assert_eq!(code_out.len(), self.num_words);

        scratch.residual.clear();
        let mut norm_sq = 0.0f64;
        for (&x, &c) in vec.iter().zip(centroid.iter()) {
            let d = x - c;
            scratch.residual.push(d);
            norm_sq += (d as f64) * (d as f64);
        }

        if norm_sq <= 0.0 {
            code_out.fill(0);
            return (0.0, 0.0, 0);
        }

        let norm = norm_sq.sqrt();
        let inv_norm = (1.0 / norm) as f32;
        for r in &mut scratch.residual {
            *r *= inv_norm;
        }

        self.rotate_into(&scratch.residual, &mut scratch.rotated);

        let mut abs_sum = 0.0f64;
        let mut popcnt = 0u32;
        for (word_idx, chunk) in scratch.rotated.as_chunks::<64>().0.iter().enumerate() {
            let mut word = 0u64;
            for (bit, &val) in chunk.iter().enumerate() {
                abs_sum += val.abs() as f64;
                if val >= 0.0 {
                    word |= 1u64 << bit;
                }
            }
            popcnt += word.count_ones();
            code_out[word_idx] = word;
        }

        let o_bar_dot_o = (abs_sum * (self.inv_sqrt_padded_dim as f64)).max(1e-12);
        let scale = (norm / o_bar_dot_o) as f32;
        (norm_sq as f32, scale, popcnt)
    }

    /// Quantize `vec` relative to its leaf `centroid` into a 1-bit code (`code1_out`) plus an
    /// inline 1-bit residual extension (`ex_code_out`), returning
    /// `(res_norm_sq, scale_1bit, ex_scale)`.
    ///
    /// The 2-bit approximation is `x_bar[j] = 4 * c_1[j] + 2 * c_ex[j] - 3 ∈ {-3, -1, +1, +3}`,
    /// choosing the magnitude threshold `tau` from a small grid around the Half-Normal optimum
    /// `0.9816 / sqrt(padded_dim)` to maximize `<o, x_bar> / ||x_bar||`. `ex_scale` is
    /// `||x - c|| / <x_bar, o>` and `scale_1bit` is identical to [`Self::encode_into_with_popcnt`].
    ///
    /// ```text
    /// let qtz = RabitqQuantizer::new(96, 7);
    /// let mut scratch = EncodeScratch::default();
    /// let mut code1 = vec![0u64; qtz.num_words()];
    /// let mut ex_code = vec![0u64; qtz.num_words()];
    /// let (res_norm_sq, scale, ex_scale) =
    ///     qtz.encode_2bit_into(&x, &c, &mut scratch, &mut code1, &mut ex_code);
    /// ```
    pub fn encode_2bit_into(
        &self,
        vec: &[f32],
        centroid: &[f32],
        scratch: &mut EncodeScratch,
        code1_out: &mut [u64],
        ex_code_out: &mut [u64],
    ) -> (f32, f32, f32) {
        debug_assert_eq!(vec.len(), self.dim);
        debug_assert_eq!(centroid.len(), self.dim);
        debug_assert_eq!(code1_out.len(), self.num_words);
        debug_assert_eq!(ex_code_out.len(), self.num_words);

        scratch.residual.clear();
        let mut norm_sq = 0.0f64;
        for (&x, &c) in vec.iter().zip(centroid.iter()) {
            let d = x - c;
            scratch.residual.push(d);
            norm_sq += (d as f64) * (d as f64);
        }
        if norm_sq <= 0.0 {
            code1_out.fill(0);
            ex_code_out.fill(0);
            return (0.0, 0.0, 0.0);
        }
        let norm = norm_sq.sqrt();
        let inv_norm = (1.0 / norm) as f32;
        for r in &mut scratch.residual {
            *r *= inv_norm;
        }
        self.rotate_into(&scratch.residual, &mut scratch.rotated);

        // 5-point magnitude-threshold grid around the Half-Normal optimum.
        const TAU_MULTIPLIERS: [f32; 5] = [0.85, 0.93, 1.0, 1.07, 1.15];
        let base_tau = 0.9816 * self.inv_sqrt_padded_dim;
        let taus = TAU_MULTIPLIERS.map(|m| base_tau * m);
        let mut large_sums = [0.0f64; 5];
        let mut large_counts = [0u32; 5];
        let mut abs_sum = 0.0f64;

        for (word_idx, chunk) in scratch.rotated.as_chunks::<64>().0.iter().enumerate() {
            let mut word = 0u64;
            for (bit, &val) in chunk.iter().enumerate() {
                if val >= 0.0 {
                    word |= 1u64 << bit;
                }
                let a = val.abs() as f64;
                abs_sum += a;
                for k in 0..TAU_MULTIPLIERS.len() {
                    if val.abs() >= taus[k] {
                        large_sums[k] += a;
                        large_counts[k] += 1;
                    }
                }
            }
            code1_out[word_idx] = word;
        }

        let padded_dim = self.padded_dim as f64;
        let mut best_k = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for k in 0..TAU_MULTIPLIERS.len() {
            let dot = abs_sum + 2.0 * large_sums[k];
            let norm_xbar = (padded_dim + 8.0 * large_counts[k] as f64).sqrt();
            let score = dot / norm_xbar.max(1e-12);
            if score > best_score {
                best_score = score;
                best_k = k;
            }
        }
        let tau = taus[best_k];
        let dot = (abs_sum + 2.0 * large_sums[best_k]).max(1e-12);

        ex_code_out.fill(0);
        for (word_idx, chunk) in scratch.rotated.as_chunks::<64>().0.iter().enumerate() {
            let c1_word = code1_out[word_idx];
            let mut ex_word = 0u64;
            for (bit, &val) in chunk.iter().enumerate() {
                let c1 = (c1_word >> bit) & 1 != 0;
                let large = val.abs() >= tau;
                if c1 == large {
                    ex_word |= 1u64 << bit;
                }
            }
            ex_code_out[word_idx] = ex_word;
        }

        let o_bar_dot_o = (abs_sum * (self.inv_sqrt_padded_dim as f64)).max(1e-12);
        let scale_1bit = (norm / o_bar_dot_o) as f32;
        let ex_scale = (norm / dot) as f32;
        (norm_sq as f32, scale_1bit, ex_scale)
    }

    /// Quantize `vec - centroid` in the rotated FWHT domain into 4-bit packed nibbles
    /// (`[0..15]`, low nibble = even dim, high nibble = odd dim).
    ///
    /// Returns `(res_norm_sq, vl, delta)` where each rotated coordinate `j` is approximated by
    /// `vl + delta * nibble[j]`. Returns `(0.0, 0.0, 0.0)` for exact zero residual.
    pub fn encode_4bit_into(
        &self,
        vec: &[f32],
        centroid: &[f32],
        scratch: &mut EncodeScratch,
        nibbles_out: &mut [u8],
    ) -> (f32, f32, f32) {
        debug_assert_eq!(vec.len(), self.dim);
        debug_assert_eq!(centroid.len(), self.dim);
        debug_assert_eq!(nibbles_out.len(), self.padded_dim / 2);

        scratch.residual.clear();
        let mut norm_sq = 0.0f64;
        for (&x, &c) in vec.iter().zip(centroid.iter()) {
            let d = x - c;
            scratch.residual.push(d);
            norm_sq += (d as f64) * (d as f64);
        }
        if norm_sq <= 0.0 {
            nibbles_out.fill(0);
            return (0.0, 0.0, 0.0);
        }
        self.rotate_into(&scratch.residual, &mut scratch.rotated);
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for &val in &scratch.rotated {
            mn = mn.min(val);
            mx = mx.max(val);
        }
        let delta = (mx - mn).max(1e-12) / 15.0;
        let inv_delta = 1.0 / delta;
        for (dst, pair) in nibbles_out.iter_mut().zip(scratch.rotated.as_chunks::<2>().0) {
            let q_lo = ((pair[0] - mn) * inv_delta).round().clamp(0.0, 15.0) as u8;
            let q_hi = ((pair[1] - mn) * inv_delta).round().clamp(0.0, 15.0) as u8;
            *dst = q_lo | (q_hi << 4);
        }
        (norm_sq as f32, mn, delta)
    }

    /// Quantize `vec` relative to its leaf `centroid`.
    pub fn encode(&self, vec: &[f32], centroid: &[f32]) -> QuantizedEntry {
        let mut scratch = EncodeScratch::default();
        let mut code = vec![0u64; self.num_words];
        let (res_norm_sq, scale) = self.encode_into(vec, centroid, &mut scratch, &mut code);
        let f_error = error_factor_from_factors(res_norm_sq, scale, self.padded_dim);
        QuantizedEntry {
            res_norm_sq,
            scale,
            f_error,
            code,
        }
    }

    /// Pre-rotate a query once for `DotProduct` searches (where query rotation is leaf-independent).
    pub fn prepare_dot_query(&self, query: &[f32]) -> QuantizedQueryBits {
        let mut rot_q = Vec::with_capacity(self.padded_dim);
        self.rotate_into(query, &mut rot_q);
        QuantizedQueryBits::from_rotated(&rot_q, self.num_words)
    }

    /// Prepare a leaf-specific 4-bit quantized query state for asymmetric RaBitQ scanning.
    pub fn prepare_leaf_query(
        &self,
        query: &[f32],
        centroid: &[f32],
        metric: DistanceMetric,
        dot_query_cache: Option<&QuantizedQueryBits>,
    ) -> LeafQueryState {
        match metric {
            DistanceMetric::L2Squared | DistanceMetric::Cosine => {
                let mut q_res = Vec::with_capacity(self.dim);
                for (&q, &c) in query.iter().zip(centroid.iter()) {
                    q_res.push(q - c);
                }
                let q_res_norm_sq = l2_squared(query, centroid);
                let zero_res_dist = search_distance(metric, query, centroid);

                let mut rot_q = Vec::with_capacity(self.padded_dim);
                self.rotate_into(&q_res, &mut rot_q);
                let q_bits = QuantizedQueryBits::from_rotated(&rot_q, self.num_words);

                LeafQueryState {
                    metric,
                    q_res_norm_sq,
                    zero_res_dist,
                    inv_sqrt_padded_dim: self.inv_sqrt_padded_dim,
                    q_bits,
                }
            }
            DistanceMetric::DotProduct => {
                let zero_res_dist = -dot_product(centroid, query);
                let q_bits = match dot_query_cache {
                    Some(cached) => cached.clone(),
                    None => self.prepare_dot_query(query),
                };
                LeafQueryState {
                    metric,
                    q_res_norm_sq: 0.0,
                    zero_res_dist,
                    inv_sqrt_padded_dim: self.inv_sqrt_padded_dim,
                    q_bits,
                }
            }
        }
    }
}

/// Symmetric `i8`-quantized rotated query split into even and odd coordinate lanes for
/// zero-shuffle AVX-512 VNNI 4-bit asymmetric scanning.
///
/// ```text
/// let q4 = pack_4bit_query(&rot_q);
/// ```
#[derive(Debug, Clone)]
pub struct Quantized4BitQuery {
    /// Quantized even-indexed coordinates `rot_q[2 * j]` in `-127..=127`.
    pub q_even: Vec<i8>,
    /// Quantized odd-indexed coordinates `rot_q[2 * j + 1]` in `-127..=127`.
    pub q_odd: Vec<i8>,
    /// Query quantization step (`max(|rot_q|) / 127.0`).
    pub delta_q: f32,
    /// Exact float sum of all rotated query coordinates (`sum(rot_q)`).
    pub sum_rot_q: f32,
}

/// Quantize a rotated query vector `rot_q` into even/odd `i8` arrays for 4-bit code scoring.
pub fn pack_4bit_query(rot_q: &[f32]) -> Quantized4BitQuery {
    debug_assert_eq!(rot_q.len() % 2, 0);
    let mut max_abs = 0.0f32;
    let mut sum = 0.0f64;
    for &v in rot_q {
        max_abs = max_abs.max(v.abs());
        sum += v as f64;
    }
    let delta_q = max_abs.max(1e-12) / 127.0;
    let inv_delta = 1.0 / delta_q;
    let half = rot_q.len() / 2;
    let mut q_even = Vec::with_capacity(half);
    let mut q_odd = Vec::with_capacity(half);
    for pair in rot_q.as_chunks::<2>().0 {
        q_even.push((pair[0] * inv_delta).round().clamp(-127.0, 127.0) as i8);
        q_odd.push((pair[1] * inv_delta).round().clamp(-127.0, 127.0) as i8);
    }
    Quantized4BitQuery {
        q_even,
        q_odd,
        delta_q,
        sum_rot_q: sum as f32,
    }
}

/// Quantize `rot_q` into 4 bit-planes in-place inside `planes`.
pub fn pack_query_bits_into(rot_q: &[f32], planes: &mut [Vec<u64>; 4]) -> QuantizedQueryMeta {
    if let Some(meta) = crate::simd::try_pack_query_bits_simd(rot_q, planes) {
        return meta;
    }
    pack_query_bits_scalar_into(rot_q, planes)
}

fn pack_query_bits_scalar_into(rot_q: &[f32], planes: &mut [Vec<u64>; 4]) -> QuantizedQueryMeta {
    let num_words = rot_q.len() / 64;
    let mut v_min = f32::INFINITY;
    let mut v_max = f32::NEG_INFINITY;
    let mut sum_q = 0.0f64;

    for &val in rot_q {
        if val < v_min {
            v_min = val;
        }
        if val > v_max {
            v_max = val;
        }
        sum_q += val as f64;
    }

    let span = v_max - v_min;
    if span <= 1e-12 {
        for plane in planes.iter_mut() {
            plane.resize(num_words, 0);
            plane.fill(0);
        }
        return QuantizedQueryMeta {
            vl: v_min,
            delta: 0.0,
            sum_q: sum_q as f32,
        };
    }

    let delta = span / 15.0;
    let inv_delta = 15.0 / span;
    for plane in planes.iter_mut() {
        plane.resize(num_words, 0);
    }

    for (word_idx, chunk) in rot_q.as_chunks::<64>().0.iter().enumerate() {
        let mut w0 = 0u64;
        let mut w1 = 0u64;
        let mut w2 = 0u64;
        let mut w3 = 0u64;
        for (bit, &val) in chunk.iter().enumerate() {
            let q_int = (((val - v_min) * inv_delta).round() as i32).clamp(0, 15) as u8;
            let mask = 1u64 << bit;
            if (q_int & 1) != 0 {
                w0 |= mask;
            }
            if (q_int & 2) != 0 {
                w1 |= mask;
            }
            if (q_int & 4) != 0 {
                w2 |= mask;
            }
            if (q_int & 8) != 0 {
                w3 |= mask;
            }
        }
        planes[0][word_idx] = w0;
        planes[1][word_idx] = w1;
        planes[2][word_idx] = w2;
        planes[3][word_idx] = w3;
    }

    QuantizedQueryMeta {
        vl: v_min,
        delta,
        sum_q: sum_q as f32,
    }
}

/// Compute `rot_q - rot_c` (using pre-rotated centroid bytes) and pack 4 bit-planes into `scratch`.
pub fn pack_query_bits_from_diff_bytes_into(
    rot_q: &[f32],
    rot_c_bytes: &[u8],
    rot_diff: &mut Vec<f32>,
    planes: &mut [Vec<u64>; 4],
) -> QuantizedQueryMeta {
    debug_assert_eq!(rot_q.len() * 4, rot_c_bytes.len());
    if let Some(meta) =
        crate::simd::try_pack_query_bits_diff_simd(rot_q, rot_c_bytes, rot_diff, planes)
    {
        return meta;
    }
    pack_query_bits_from_diff_bytes_scalar_into(rot_q, rot_c_bytes, rot_diff, planes)
}

fn pack_query_bits_from_diff_bytes_scalar_into(
    rot_q: &[f32],
    rot_c_bytes: &[u8],
    rot_diff: &mut Vec<f32>,
    planes: &mut [Vec<u64>; 4],
) -> QuantizedQueryMeta {
    rot_diff.resize(rot_q.len(), 0.0);

    #[cfg(target_endian = "little")]
    if let Ok(rot_c) = bytemuck::try_cast_slice::<u8, f32>(rot_c_bytes) {
        for ((d, &q), &c) in rot_diff.iter_mut().zip(rot_q.iter()).zip(rot_c.iter()) {
            *d = q - c;
        }
        return pack_query_bits_into(rot_diff, planes);
    }

    for ((d, &q), &chunk) in rot_diff
        .iter_mut()
        .zip(rot_q.iter())
        .zip(rot_c_bytes.as_chunks::<4>().0.iter())
    {
        let c = f32::from_le_bytes(chunk);
        *d = q - c;
    }
    pack_query_bits_into(rot_diff, planes)
}

/// 4-bit scalar-quantized rotated query split into 4 bit-planes for `AND + popcount` scans.
#[derive(Debug, Clone)]
pub struct QuantizedQueryBits {
    pub vl: f32,
    pub delta: f32,
    pub sum_q: f32,
    pub planes: [Vec<u64>; 4],
}

impl QuantizedQueryBits {
    fn from_rotated(rot_q: &[f32], num_words: usize) -> Self {
        let mut planes = std::array::from_fn(|_| vec![0u64; num_words]);
        let meta = pack_query_bits_into(rot_q, &mut planes);
        Self {
            vl: meta.vl,
            delta: meta.delta,
            sum_q: meta.sum_q,
            planes,
        }
    }
}

/// Precomputed query state for scanning quantized entries in a single leaf.
#[derive(Debug, Clone)]
pub struct LeafQueryState {
    metric: DistanceMetric,
    q_res_norm_sq: f32,
    zero_res_dist: f32,
    inv_sqrt_padded_dim: f32,
    q_bits: QuantizedQueryBits,
}

impl LeafQueryState {
    /// Estimate the search distance to a quantized entry using bitwise `AND + popcount`.
    #[inline]
    pub fn estimate_distance(
        &self,
        res_norm_sq: f32,
        scale: f32,
        code_words: &[u64],
    ) -> f32 {
        if res_norm_sq == 0.0 {
            return self.zero_res_dist;
        }

        let q0 = &self.q_bits.planes[0];
        let q1 = &self.q_bits.planes[1];
        let q2 = &self.q_bits.planes[2];
        let q3 = &self.q_bits.planes[3];

        debug_assert_eq!(code_words.len(), q0.len());

        let mut p_x = 0u32;
        let mut p0 = 0u32;
        let mut p1 = 0u32;
        let mut p2 = 0u32;
        let mut p3 = 0u32;

        for (i, &x) in code_words.iter().enumerate() {
            p_x += x.count_ones();
            p0 += (x & q0[i]).count_ones();
            p1 += (x & q1[i]).count_ones();
            p2 += (x & q2[i]).count_ones();
            p3 += (x & q3[i]).count_ones();
        }

        let weighted_pop = (p0 + (p1 << 1) + (p2 << 2) + (p3 << 3)) as f32;
        let sum_x_q = self.q_bits.vl * (p_x as f32) + self.q_bits.delta * weighted_pop;
        let o_bar_dot_q = (2.0 * sum_x_q - self.q_bits.sum_q) * self.inv_sqrt_padded_dim;
        let est_r_dot_q = scale * o_bar_dot_q;

        match self.metric {
            DistanceMetric::L2Squared => {
                (res_norm_sq + self.q_res_norm_sq - 2.0 * est_r_dot_q).max(0.0)
            }
            DistanceMetric::Cosine => {
                (0.5 * (res_norm_sq + self.q_res_norm_sq - 2.0 * est_r_dot_q)).max(0.0)
            }
            DistanceMetric::DotProduct => self.zero_res_dist - est_r_dot_q,
        }
    }
}

#[inline]
fn fwht_in_place(buf: &mut [f32], inv_sqrt_n: f32) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut h = 1;
    while h < n {
        for chunk in buf.chunks_exact_mut(h * 2) {
            let (left, right) = chunk.split_at_mut(h);
            for (a, b) in left.iter_mut().zip(right.iter_mut()) {
                let x = *a;
                let y = *b;
                *a = x + y;
                *b = x - y;
            }
        }
        h *= 2;
    }
    for x in buf.iter_mut() {
        *x *= inv_sqrt_n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use izzydb_core::metric::prepare_vector;

    #[test]
    fn test_fwht_preserves_norm_and_dot_product() {
        let mut rng = SmallRng::seed_from_u64(7);
        for dim in [8, 12, 96, 128, 384] {
            let qtz = RabitqQuantizer::new(dim, 42);
            let a: Vec<f32> = (0..dim).map(|_| rng.random_range(-2.0..2.0)).collect();
            let b: Vec<f32> = (0..dim).map(|_| rng.random_range(-2.0..2.0)).collect();

            let mut ra = Vec::new();
            let mut rb = Vec::new();
            qtz.rotate_into(&a, &mut ra);
            qtz.rotate_into(&b, &mut rb);

            let orig_dot = dot_product(&a, &b);
            let rot_dot = dot_product(&ra, &rb);
            assert!(
                (orig_dot - rot_dot).abs() < 1e-3,
                "dim={dim}: orig_dot={orig_dot}, rot_dot={rot_dot}"
            );

            let orig_norm = dot_product(&a, &a);
            let rot_norm = dot_product(&ra, &ra);
            assert!(
                (orig_norm - rot_norm).abs() < 1e-3,
                "dim={dim}: orig_norm={orig_norm}, rot_norm={rot_norm}"
            );
        }
    }

    #[test]
    fn test_rabitq_estimator_unbiased_across_metrics() {
        let mut rng = SmallRng::seed_from_u64(123);
        let dim = 256;
        let qtz = RabitqQuantizer::new(dim, 99);

        for metric in [
            DistanceMetric::L2Squared,
            DistanceMetric::Cosine,
            DistanceMetric::DotProduct,
        ] {
            let raw_c: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
            let c = prepare_vector(&raw_c, dim, metric).unwrap();
            let raw_q: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
            let q = prepare_vector(&raw_q, dim, metric).unwrap();

            let dot_cache = if metric == DistanceMetric::DotProduct {
                Some(qtz.prepare_dot_query(&q))
            } else {
                None
            };
            let state = qtz.prepare_leaf_query(&q, &c, metric, dot_cache.as_ref());

            let mut sum_err = 0.0f64;
            let trials = 200;
            for _ in 0..trials {
                let raw_x: Vec<f32> = c
                    .iter()
                    .map(|&ci| ci + rng.random_range(-0.3..0.3))
                    .collect();
                let x = prepare_vector(&raw_x, dim, metric).unwrap();
                let entry = qtz.encode(&x, &c);
                let exact = search_distance(metric, &q, &x);
                let est = state.estimate_distance(entry.res_norm_sq, entry.scale, &entry.code);
                sum_err += (est - exact) as f64;
            }
            let mean_bias = (sum_err / trials as f64).abs();
            assert!(
                mean_bias < 0.25,
                "metric={metric:?}: mean_bias={mean_bias} unexpectedly high"
            );
        }
    }

    #[test]
    fn test_zero_residual_exact_distance() {
        let qtz = RabitqQuantizer::new(16, 1);
        let c = vec![0.25f32; 16];
        let q = vec![-0.5f32; 16];
        let entry = qtz.encode(&c, &c);
        assert_eq!(entry.res_norm_sq, 0.0);
        assert_eq!(entry.scale, 0.0);

        for metric in [DistanceMetric::L2Squared, DistanceMetric::DotProduct] {
            let state = qtz.prepare_leaf_query(&q, &c, metric, None);
            let est = state.estimate_distance(entry.res_norm_sq, entry.scale, &entry.code);
            let exact = search_distance(metric, &q, &c);
            assert!((est - exact).abs() < 1e-6);
        }
    }

    #[test]
    fn test_4bit_nibble_encode_and_simd_parity() {
        let mut rng = SmallRng::seed_from_u64(999);
        for dim in [64usize, 128, 256] {
            let qtz = RabitqQuantizer::new(dim, 123);
            let nibble_len = qtz.padded_dim() / 2;
            let ref_vec: Vec<f32> = (0..dim).map(|_| rng.random_range(-0.5..0.5)).collect();
            let vec: Vec<f32> = ref_vec
                .iter()
                .map(|&r| r + rng.random_range(-1.0..1.0))
                .collect();
            let q: Vec<f32> = ref_vec
                .iter()
                .map(|&r| r + rng.random_range(-1.0..1.0))
                .collect();
            let mut scratch = EncodeScratch::default();
            let mut nibbles = vec![0u8; nibble_len];
            let (res_norm_sq, vl, delta) = qtz.encode_4bit_into(&vec, &ref_vec, &mut scratch, &mut nibbles);

            let mut q_res = vec![0.0f32; dim];
            for i in 0..dim {
                q_res[i] = q[i] - ref_vec[i];
            }
            let mut rot_q = Vec::new();
            qtz.rotate_into(&q_res, &mut rot_q);
            let q4 = pack_4bit_query(&rot_q);

            let mut slot_buf = Vec::with_capacity(12 + nibble_len);
            slot_buf.extend_from_slice(&res_norm_sq.to_le_bytes());
            slot_buf.extend_from_slice(&vl.to_le_bytes());
            slot_buf.extend_from_slice(&delta.to_le_bytes());
            slot_buf.extend_from_slice(&nibbles);

            let mut slab = Vec::new();
            slab.extend_from_slice(&slot_buf);
            let mut out = vec![0.0f32; 1];
            crate::simd::score_packed_4bit_batch(
                &slab,
                &[0],
                12 + nibble_len,
                &q4.q_even,
                &q4.q_odd,
                q4.delta_q,
                q4.sum_rot_q,
                l2_squared(&q, &ref_vec),
                l2_squared(&q, &ref_vec),
                DistanceMetric::L2Squared,
                &mut out,
            );
            let single = crate::simd::score_packed_4bit_slot::<{ crate::simd::METRIC_L2 }>(
                &slot_buf,
                &q4.q_even,
                &q4.q_odd,
                q4.delta_q,
                q4.sum_rot_q,
                l2_squared(&q, &ref_vec),
                l2_squared(&q, &ref_vec),
            );
            assert!((out[0] - single).abs() < 1e-4);
            let exact = l2_squared(&q, &vec);
            assert!(
                (out[0] - exact).abs() / exact.max(1.0) < 0.05,
                "dim={dim}: est={} exact={exact}",
                out[0]
            );
        }
    }

    #[test]
    fn test_simd_pack_query_bits_bit_identical_to_scalar() {
        let mut rng = SmallRng::seed_from_u64(2026);
        for dim in [64usize, 128, 192, 256, 512] {
            let num_words = dim / 64;
            for trial in 0..40 {
                let mut rot_q: Vec<f32> = (0..dim)
                    .map(|_| rng.random_range(-4.0f32..4.0f32))
                    .collect();
                // Inject exact half-integer grid boundaries and constant-span degenerate cases.
                if trial == 0 {
                    rot_q.fill(0.25);
                } else if trial == 1 {
                    let v_min = 0.0f32;
                    let v_max = 15.0f32;
                    for (idx, val) in rot_q.iter_mut().enumerate() {
                        *val = match idx % 4 {
                            0 => v_min,
                            1 => v_max,
                            2 => ((idx % 15) as f32) + 0.5,
                            _ => (((idx % 15) as f32) + 0.5).next_down(),
                        };
                    }
                }
                let rot_c: Vec<f32> = if trial == 0 {
                    vec![0.25f32; dim]
                } else {
                    (0..dim)
                        .map(|_| rng.random_range(-2.0f32..2.0f32))
                        .collect()
                };
                let rot_c_bytes: Vec<u8> = rot_c.iter().flat_map(|f| f.to_le_bytes()).collect();

                let mut planes_simd = std::array::from_fn(|_| vec![0u64; num_words]);
                let mut planes_scalar = std::array::from_fn(|_| vec![0u64; num_words]);
                let meta_simd = pack_query_bits_into(&rot_q, &mut planes_simd);
                let meta_scalar = pack_query_bits_scalar_into(&rot_q, &mut planes_scalar);
                assert_eq!(meta_simd.vl.to_bits(), meta_scalar.vl.to_bits());
                assert_eq!(meta_simd.delta.to_bits(), meta_scalar.delta.to_bits());
                assert!(
                    (meta_simd.sum_q - meta_scalar.sum_q).abs() <= 1e-4,
                    "sum_q mismatch: {} vs {}",
                    meta_simd.sum_q,
                    meta_scalar.sum_q
                );
                assert_eq!(planes_simd, planes_scalar, "planes mismatch dim={dim} trial={trial}");

                let mut diff_simd = Vec::new();
                let mut diff_scalar = Vec::new();
                let mut dp_simd = std::array::from_fn(|_| vec![0u64; num_words]);
                let mut dp_scalar = std::array::from_fn(|_| vec![0u64; num_words]);
                let dm_simd = pack_query_bits_from_diff_bytes_into(
                    &rot_q,
                    &rot_c_bytes,
                    &mut diff_simd,
                    &mut dp_simd,
                );
                let dm_scalar = pack_query_bits_from_diff_bytes_scalar_into(
                    &rot_q,
                    &rot_c_bytes,
                    &mut diff_scalar,
                    &mut dp_scalar,
                );
                assert_eq!(dm_simd.vl.to_bits(), dm_scalar.vl.to_bits());
                assert_eq!(dm_simd.delta.to_bits(), dm_scalar.delta.to_bits());
                assert!(
                    (dm_simd.sum_q - dm_scalar.sum_q).abs() <= 1e-4,
                    "diff sum_q mismatch: {} vs {}",
                    dm_simd.sum_q,
                    dm_scalar.sum_q
                );
                assert_eq!(dp_simd, dp_scalar, "diff planes mismatch dim={dim} trial={trial}");
            }
        }
    }
    #[test]
    fn test_pack_query_values_from_diff_bytes_matches_scalar() {
        let mut rng = SmallRng::seed_from_u64(2027);
        for len in [64usize, 128, 256, 512] {
            for trial in 0..24 {
                let (rot_q, rot_c): (Vec<f32>, Vec<f32>) = if trial == 0 {
                    // Exact half-integer quantization grid boundaries (span = 15).
                    let rot_q = (0..len)
                        .map(|i| match i {
                            0 => 0.0f32,
                            1 => 15.0f32,
                            _ => ((i % 15) as f32) + 0.5,
                        })
                        .collect();
                    (rot_q, vec![0.0f32; len])
                } else if trial == 1 {
                    // Constant residual span -> degenerate quantization.
                    (vec![0.25f32; len], vec![0.25f32; len])
                } else {
                    let rot_q: Vec<f32> =
                        (0..len).map(|_| rng.random_range(-4.0f32..4.0f32)).collect();
                    let rot_c: Vec<f32> =
                        (0..len).map(|_| rng.random_range(-2.0f32..2.0f32)).collect();
                    (rot_q, rot_c)
                };
                let rot_c_bytes: Vec<u8> =
                    rot_c.iter().flat_map(|f| f.to_le_bytes()).collect();
                let rot_diff: Vec<f32> = rot_q
                    .iter()
                    .zip(rot_c.iter())
                    .map(|(&q, &c)| q - c)
                    .collect();
                let mut q_ref = vec![0u8; len];
                let meta_ref = pack_query_values(&rot_diff, &mut q_ref);
                let mut q_new = vec![0u8; len];
                let meta_new =
                    pack_query_values_from_diff_bytes(&rot_q, &rot_c_bytes, &mut q_new);
                assert_eq!(q_new, q_ref, "q_values mismatch len={len} trial={trial}");
                assert_eq!(meta_new.vl.to_bits(), meta_ref.vl.to_bits());
                assert_eq!(meta_new.delta.to_bits(), meta_ref.delta.to_bits());
                assert!(
                    (meta_new.sum_q - meta_ref.sum_q).abs()
                        <= 1e-3 * meta_ref.sum_q.abs().max(1.0),
                    "sum_q mismatch len={len} trial={trial}: {} vs {}",
                    meta_new.sum_q,
                    meta_ref.sum_q
                );
            }
        }
    }

    #[test]
    fn test_f_error_lower_bound_coverage() {
        let mut rng = SmallRng::seed_from_u64(4242);
        for dim in [64usize, 96, 128, 768, 1536] {
            let qtz = RabitqQuantizer::new(dim, 7);
            for metric in [
                DistanceMetric::L2Squared,
                DistanceMetric::Cosine,
                DistanceMetric::DotProduct,
            ] {
                let raw_c: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
                let c = prepare_vector(&raw_c, dim, metric).unwrap();
                let trials = 1200;
                let mut covered = 0usize;
                for _ in 0..trials {
                    let raw_x: Vec<f32> =
                        c.iter().map(|&ci| ci + rng.random_range(-0.4..0.4)).collect();
                    let x = prepare_vector(&raw_x, dim, metric).unwrap();
                    let raw_q: Vec<f32> =
                        c.iter().map(|&ci| ci + rng.random_range(-0.4..0.4)).collect();
                    let q = prepare_vector(&raw_q, dim, metric).unwrap();
                    let cache = if metric == DistanceMetric::DotProduct {
                        Some(qtz.prepare_dot_query(&q))
                    } else {
                        None
                    };
                    let state = qtz.prepare_leaf_query(&q, &c, metric, cache.as_ref());
                    let entry = qtz.encode(&x, &c);
                    let exact = search_distance(metric, &q, &x);
                    let est = state.estimate_distance(entry.res_norm_sq, entry.scale, &entry.code);
                    let (rot_res, res_norm_sq) = if metric == DistanceMetric::DotProduct {
                        let mut r = Vec::new();
                        qtz.rotate_into(&q, &mut r);
                        (r, dot_product(&q, &q))
                    } else {
                        let q_res: Vec<f32> =
                            q.iter().zip(c.iter()).map(|(&a, &b)| a - b).collect();
                        let mut r = Vec::new();
                        qtz.rotate_into(&q_res, &mut r);
                        (r, l2_squared(&q, &c))
                    };
                    let g = query_error_factor(&rot_res, res_norm_sq, qtz.padded_dim());
                    let err_scale = match metric {
                        DistanceMetric::L2Squared => 2.0f32,
                        _ => 1.0f32,
                    };
                    let err = err_scale * entry.f_error * g;
                    let lb = est - err;
                    if lb <= exact + 1e-5 {
                        covered += 1;
                    }
                }
                let frac = covered as f64 / trials as f64;
                assert!(
                    frac >= 0.99,
                    "dim={dim} metric={metric:?}: lower-bound coverage {frac:.3} below 0.99"
                );
            }
        }
    }


    #[test]
    fn test_ex1_f_error_lower_bound_coverage() {
        let mut rng = SmallRng::seed_from_u64(4243);
        for dim in [64usize, 96, 128, 768] {
            let qtz = RabitqQuantizer::new(dim, 7);
            let words = qtz.num_words();
            let padded_dim = qtz.padded_dim();
            for metric in [
                DistanceMetric::L2Squared,
                DistanceMetric::Cosine,
                DistanceMetric::DotProduct,
            ] {
                let raw_c: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
                let c = prepare_vector(&raw_c, dim, metric).unwrap();
                let trials = 600;
                let mut covered = 0usize;
                let mut scratch = EncodeScratch::default();
                let mut code1 = vec![0u64; words];
                let mut ex = vec![0u64; words];
                for _ in 0..trials {
                    let raw_x: Vec<f32> =
                        c.iter().map(|&ci| ci + rng.random_range(-0.4..0.4)).collect();
                    let x = prepare_vector(&raw_x, dim, metric).unwrap();
                    let raw_q: Vec<f32> =
                        c.iter().map(|&ci| ci + rng.random_range(-0.4..0.4)).collect();
                    let q = prepare_vector(&raw_q, dim, metric).unwrap();
                    let (res_norm_sq, _scale, ex_scale) = qtz.encode_2bit_into(
                        &x,
                        &c,
                        &mut scratch,
                        &mut code1,
                        &mut ex,
                    );
                    let mut rot_diff = Vec::new();
                    let (q_res_norm_sq, zero_res_dist) = match metric {
                        DistanceMetric::L2Squared => {
                            let q_res: Vec<f32> =
                                q.iter().zip(c.iter()).map(|(&a, &b)| a - b).collect();
                            qtz.rotate_into(&q_res, &mut rot_diff);
                            let d2 = l2_squared(&q, &c);
                            (d2, d2)
                        }
                        DistanceMetric::Cosine => {
                            let q_res: Vec<f32> =
                                q.iter().zip(c.iter()).map(|(&a, &b)| a - b).collect();
                            qtz.rotate_into(&q_res, &mut rot_diff);
                            let d2 = l2_squared(&q, &c);
                            (d2, (1.0 - dot_product(&q, &c)).max(0.0))
                        }
                        DistanceMetric::DotProduct => {
                            qtz.rotate_into(&q, &mut rot_diff);
                            (0.0, -dot_product(&q, &c))
                        }
                    };
                    let g_error = match metric {
                        DistanceMetric::DotProduct => {
                            query_error_factor(&rot_diff, dot_product(&q, &q), padded_dim)
                        }
                        _ => query_error_factor(&rot_diff, q_res_norm_sq, padded_dim),
                    };
                    let sum_rot_q: f32 = rot_diff.iter().sum();
                    let (_, lb) = crate::simd::refine_ex1_candidate(
                        &code1,
                        &ex,
                        &rot_diff,
                        sum_rot_q,
                        res_norm_sq,
                        ex_scale,
                        q_res_norm_sq,
                        zero_res_dist,
                        g_error,
                        metric,
                    );
                    let exact = search_distance(metric, &q, &x);
                    if lb <= exact + 1e-5 {
                        covered += 1;
                    }
                }
                let frac = covered as f64 / trials as f64;
                assert!(
                    frac >= 0.99,
                    "ex1 dim={dim} metric={metric:?}: lower-bound coverage {frac:.4} below 0.99"
                );
            }
        }
    }

    #[test]
    fn test_ex1_two_bit_mse_improves_over_one_bit() {
        let mut rng = SmallRng::seed_from_u64(990);
        let dim = 96;
        let qtz = RabitqQuantizer::new(dim, 11);
        let words = qtz.num_words();
        let padded_dim = qtz.padded_dim();
        let metric = DistanceMetric::L2Squared;
        let raw_c: Vec<f32> = (0..dim).map(|_| rng.random_range(-1.0..1.0)).collect();
        let c = prepare_vector(&raw_c, dim, metric).unwrap();
        let mut scratch = EncodeScratch::default();
        let mut code1 = vec![0u64; words];
        let mut ex = vec![0u64; words];
        let mut mse1 = 0.0f64;
        let mut mse2 = 0.0f64;
        let trials = 200;
        for _ in 0..trials {
            let raw_x: Vec<f32> =
                c.iter().map(|&ci| ci + rng.random_range(-0.4..0.4)).collect();
            let x = prepare_vector(&raw_x, dim, metric).unwrap();
            let raw_q: Vec<f32> =
                c.iter().map(|&ci| ci + rng.random_range(-0.4..0.4)).collect();
            let q = prepare_vector(&raw_q, dim, metric).unwrap();
            let (res_norm_sq, scale) = qtz.encode_into(&x, &c, &mut scratch, &mut code1);
            let mut code_copy = code1.clone();
            let (res2, _scale2, ex_scale) =
                qtz.encode_2bit_into(&x, &c, &mut scratch, &mut code_copy, &mut ex);
            let q_res: Vec<f32> = q.iter().zip(c.iter()).map(|(&a, &b)| a - b).collect();
            let mut rot_diff = Vec::new();
            qtz.rotate_into(&q_res, &mut rot_diff);
            let q_res_norm_sq = l2_squared(&q, &c);
            let state = qtz.prepare_leaf_query(&q, &c, metric, None);
            let est1 = state.estimate_distance(res_norm_sq, scale, &code_copy);
            let g_error = query_error_factor(&rot_diff, q_res_norm_sq, padded_dim);
            let (est2, _) = crate::simd::refine_ex1_candidate(
                &code_copy,
                &ex,
                &rot_diff,
                rot_diff.iter().sum(),
                res2,
                ex_scale,
                q_res_norm_sq,
                q_res_norm_sq,
                g_error,
                metric,
            );
            let exact = l2_squared(&q, &x);
            mse1 += ((est1 - exact) as f64).powi(2);
            mse2 += ((est2 - exact) as f64).powi(2);
        }
        mse1 /= trials as f64;
        mse2 /= trials as f64;
        assert!(
            mse2 < mse1 * 0.6,
            "2-bit MSE {mse2} should be significantly lower than 1-bit MSE {mse1}"
        );
    }
}
