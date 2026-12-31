//! Runtime-dispatched SIMD kernels for 256-slot `ColumnBlock` filter evaluation.
//!
//! All entry points operate on a hoisted typed payload slice (256 values of one width), a
//! candidate mask already intersected with the block's present bitmap, and return the matching
//! slots as a `[u64; 4]` mask. Each 64-slot word is gated independently: empty words are
//! skipped, sparse words iterate only their active bits with a hoisted typed slice, and dense
//! words run the runtime-selected SIMD kernel.
//!
//! ```text
//! let tier = ColumnSimdTier::detect();
//! let deltas: &[u8] = /* 256 one-byte FOR deltas */;
//! let matched = eq_u8(tier, deltas, active_mask, 42);
//! ```

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod aarch64;
mod scalar;
#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
mod x86;

use crate::column::CmpOp;

/// Runtime-detected SIMD execution tier for column block filter kernels.
///
/// Detection prefers the widest available kernel and falls back to portable scalar code:
/// AVX-512F + AVX-512BW, then AVX2 on x86_64; NEON on aarch64; scalar elsewhere.
///
/// ```text
/// let tier = ColumnSimdTier::detect();
/// // e.g. ColumnSimdTier::Avx512 on a modern x86_64 machine
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColumnSimdTier {
    /// AVX-512F + AVX-512BW kernels (x86_64 little-endian).
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    Avx512,
    /// AVX2 kernels (x86_64 little-endian).
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    Avx2,
    /// NEON kernels (aarch64 little-endian).
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    Neon,
    /// Portable scalar fallback.
    Scalar,
}

impl ColumnSimdTier {
    /// Detect the best available kernel tier for this CPU.
    #[inline]
    pub fn detect() -> Self {
        #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
        {
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
            {
                return Self::Avx512;
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                return Self::Avx2;
            }
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            if cfg!(target_feature = "neon")
                || std::arch::is_aarch64_feature_detected!("neon")
            {
                return Self::Neon;
            }
        }
        Self::Scalar
    }

    /// Short human-readable tier name (for benchmark reports and diagnostics).
    #[inline]
    pub fn name(self) -> &'static str {
        match self {
            #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
            Self::Avx512 => "avx512",
            #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
            Self::Avx2 => "avx2",
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            Self::Neon => "neon",
            Self::Scalar => "scalar",
        }
    }
}

// Sparse/dense gating thresholds: SIMD runs once a 64-slot word has at least this many active
// candidates. Narrow width kernels read fewer cache lines, so they pay off at lower density.
const THRESHOLD_U8: u32 = 2;
const THRESHOLD_U16: u32 = 4;
const THRESHOLD_U32: u32 = 8;
const THRESHOLD_WIDE: u32 = 12;

/// Word geometry and sparse/dense density threshold for one element width.
#[derive(Debug, Clone, Copy)]
struct GateSpec {
    word_bytes: usize,
    threshold: u32,
}

#[inline(always)]
fn eval_gated(
    tier: ColumnSimdTier,
    bytes: &[u8],
    spec: GateSpec,
    active: [u64; 4],
    sparse: impl Fn(&[u8], u64) -> u64,
    scalar_dense: impl Fn(&[u8]) -> u64,
    dense: impl Fn(&[u8]) -> u64,
) -> [u64; 4] {
    let GateSpec { word_bytes, threshold } = spec;
    let counts = [
        active[0].count_ones(),
        active[1].count_ones(),
        active[2].count_ones(),
        active[3].count_ones(),
    ];
    let mut out = [0u64; 4];
    if counts.iter().all(|&count| count < threshold) {
        // Sparse blocks never touch the backend dispatch path (keeps the scalar and SIMD
        // tiers identical and avoids register spills in this common candidate-batch case).
        for w in 0..4 {
            let a = active[w];
            if a == 0 {
                continue;
            }
            let word = &bytes[w * word_bytes..(w + 1) * word_bytes];
            out[w] = sparse(word, a);
        }
        return out;
    }
    for w in 0..4 {
        let a = active[w];
        if a == 0 {
            continue;
        }
        let word = &bytes[w * word_bytes..(w + 1) * word_bytes];
        out[w] = if counts[w] < threshold {
            sparse(word, a)
        } else if tier == ColumnSimdTier::Scalar {
            scalar_dense(word) & a
        } else {
            dense(word) & a
        };
    }
    out
}

macro_rules! dispatch_word {
    ($name:ident, $x86:ident, $neon:ident, $($arg:ident : $ty:ty),*) => {
        #[inline]
        fn $name(tier: ColumnSimdTier, bytes: &[u8], $($arg: $ty),*) -> u64 {
            match tier {
                #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
                ColumnSimdTier::Avx512 | ColumnSimdTier::Avx2 => unsafe {
                    x86::$x86(tier, bytes, $($arg),*)
                },
                #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                ColumnSimdTier::Neon => unsafe { aarch64::$neon(bytes, $($arg),*) },
                _ => unreachable!("scalar tier is handled before SIMD dispatch"),
            }
        }
    };
}

dispatch_word!(dispatch_eq_u8, eq_u8_word, eq_u8_word, value: u8);
dispatch_word!(dispatch_cmp_u8, cmp_u8_word, cmp_u8_word, value: u8, op: CmpOp);
dispatch_word!(dispatch_range_u8, range_u8_word, range_u8_word, lo: u8, hi: u8);
dispatch_word!(dispatch_in_u8, in_u8_word, in_u8_word, values: &[u8]);

dispatch_word!(dispatch_eq_u16, eq_u16_word, eq_u16_word, value: u16);
dispatch_word!(dispatch_cmp_u16, cmp_u16_word, cmp_u16_word, value: u16, op: CmpOp);
dispatch_word!(dispatch_range_u16, range_u16_word, range_u16_word, lo: u16, hi: u16);
dispatch_word!(dispatch_in_u16, in_u16_word, in_u16_word, values: &[u16]);

dispatch_word!(dispatch_eq_u32, eq_u32_word, eq_u32_word, value: u32);
dispatch_word!(dispatch_cmp_u32, cmp_u32_word, cmp_u32_word, value: u32, op: CmpOp);
dispatch_word!(dispatch_range_u32, range_u32_word, range_u32_word, lo: u32, hi: u32);
dispatch_word!(dispatch_in_u32, in_u32_word, in_u32_word, values: &[u32]);

dispatch_word!(dispatch_eq_i64, eq_i64_word, eq_i64_word, value: i64);
dispatch_word!(dispatch_cmp_i64, cmp_i64_word, cmp_i64_word, value: i64, op: CmpOp);
dispatch_word!(dispatch_in_i64, in_i64_word, in_i64_word, values: &[i64]);

dispatch_word!(dispatch_eq_u64, eq_u64_word, eq_u64_word, value: u64);
dispatch_word!(dispatch_cmp_u64, cmp_u64_word, cmp_u64_word, value: u64, op: CmpOp);
dispatch_word!(dispatch_in_u64, in_u64_word, in_u64_word, values: &[u64]);

dispatch_word!(dispatch_eq_f64, eq_f64_word, eq_f64_word, value: f64);
dispatch_word!(dispatch_cmp_f64, cmp_f64_word, cmp_f64_word, value: f64, op: CmpOp);
dispatch_word!(dispatch_in_f64, in_f64_word, in_f64_word, values: &[f64]);

// ============================================================================
// Narrow unsigned kernels (FOR deltas and dictionary codes)
// ============================================================================

/// Evaluate `dst[i] == value` over 256 `u8` slots, restricted to `active`.
#[inline]
pub fn eq_u8(
    tier: ColumnSimdTier,
    bytes: &[u8],
    active: [u64; 4],
    value: u8,
) -> [u64; 4] {
    debug_assert_eq!(bytes.len(), 256);
    if active == [0; 4] {
        return [0; 4];
    }
    eval_gated(
        tier,
        bytes,
        GateSpec {
            word_bytes: 64,
            threshold: THRESHOLD_U8,
        },
        active,
        |word, a| scalar::sparse_u8_word(word, a, |v| v == value),
        |word| scalar::dense_u8_word(word, |v| v == value),
        |word| dispatch_eq_u8(tier, word, value),
    )
}

/// Evaluate `dst[i] <op> value` over 256 `u8` slots, restricted to `active`.
#[inline]
pub fn cmp_u8(
    tier: ColumnSimdTier,
    bytes: &[u8],
    active: [u64; 4],
    op: CmpOp,
    value: u8,
) -> [u64; 4] {
    debug_assert_eq!(bytes.len(), 256);
    if active == [0; 4] {
        return [0; 4];
    }
    eval_gated(
        tier,
        bytes,
        GateSpec {
            word_bytes: 64,
            threshold: THRESHOLD_U8,
        },
        active,
        |word, a| scalar::sparse_u8_word(word, a, |v| scalar::cmp_ord_matches(v.cmp(&value), op)),
        |word| scalar::dense_u8_word(word, |v| scalar::cmp_ord_matches(v.cmp(&value), op)),
        |word| dispatch_cmp_u8(tier, word, value, op),
    )
}

/// Evaluate `lo <= dst[i] <= hi` over 256 `u8` slots, restricted to `active`.
#[inline]
pub fn range_u8(
    tier: ColumnSimdTier,
    bytes: &[u8],
    active: [u64; 4],
    lo: u8,
    hi: u8,
) -> [u64; 4] {
    debug_assert_eq!(bytes.len(), 256);
    if active == [0; 4] || lo > hi {
        return [0; 4];
    }
    eval_gated(
        tier,
        bytes,
        GateSpec {
            word_bytes: 64,
            threshold: THRESHOLD_U8,
        },
        active,
        |word, a| scalar::sparse_u8_word(word, a, |v| v >= lo && v <= hi),
        |word| scalar::dense_u8_word(word, |v| v >= lo && v <= hi),
        |word| dispatch_range_u8(tier, word, lo, hi),
    )
}

/// Evaluate `dst[i] in values` over 256 `u8` slots, restricted to `active`.
#[inline]
pub fn in_u8(
    tier: ColumnSimdTier,
    bytes: &[u8],
    active: [u64; 4],
    values: &[u8],
) -> [u64; 4] {
    debug_assert_eq!(bytes.len(), 256);
    if active == [0; 4] || values.is_empty() {
        return [0; 4];
    }
    eval_gated(
        tier,
        bytes,
        GateSpec {
            word_bytes: 64,
            threshold: THRESHOLD_U8,
        },
        active,
        |word, a| scalar::sparse_u8_word(word, a, |v| values.contains(&v)),
        |word| scalar::dense_u8_word(word, |v| values.contains(&v)),
        |word| dispatch_in_u8(tier, word, values),
    )
}

/// Evaluate `dst[i] == value` over 256 `u16` slots, restricted to `active`.
#[inline]
pub fn eq_u16(
    tier: ColumnSimdTier,
    bytes: &[u8],
    active: [u64; 4],
    value: u16,
) -> [u64; 4] {
    debug_assert_eq!(bytes.len(), 512);
    if active == [0; 4] {
        return [0; 4];
    }
    eval_gated(
        tier,
        bytes,
        GateSpec {
            word_bytes: 128,
            threshold: THRESHOLD_U16,
        },
        active,
        |word, a| scalar::sparse_u16_word(word, a, |v| v == value),
        |word| scalar::dense_u16_word(word, |v| v == value),
        |word| dispatch_eq_u16(tier, word, value),
    )
}

/// Evaluate `dst[i] <op> value` over 256 `u16` slots, restricted to `active`.
#[inline]
pub fn cmp_u16(
    tier: ColumnSimdTier,
    bytes: &[u8],
    active: [u64; 4],
    op: CmpOp,
    value: u16,
) -> [u64; 4] {
    debug_assert_eq!(bytes.len(), 512);
    if active == [0; 4] {
        return [0; 4];
    }
    eval_gated(
        tier,
        bytes,
        GateSpec {
            word_bytes: 128,
            threshold: THRESHOLD_U16,
        },
        active,
        |word, a| scalar::sparse_u16_word(word, a, |v| scalar::cmp_ord_matches(v.cmp(&value), op)),
        |word| scalar::dense_u16_word(word, |v| scalar::cmp_ord_matches(v.cmp(&value), op)),
        |word| dispatch_cmp_u16(tier, word, value, op),
    )
}

/// Evaluate `lo <= dst[i] <= hi` over 256 `u16` slots, restricted to `active`.
#[inline]
pub fn range_u16(
    tier: ColumnSimdTier,
    bytes: &[u8],
    active: [u64; 4],
    lo: u16,
    hi: u16,
) -> [u64; 4] {
    debug_assert_eq!(bytes.len(), 512);
    if active == [0; 4] || lo > hi {
        return [0; 4];
    }
    eval_gated(
        tier,
        bytes,
        GateSpec {
            word_bytes: 128,
            threshold: THRESHOLD_U16,
        },
        active,
        |word, a| scalar::sparse_u16_word(word, a, |v| v >= lo && v <= hi),
        |word| scalar::dense_u16_word(word, |v| v >= lo && v <= hi),
        |word| dispatch_range_u16(tier, word, lo, hi),
    )
}

/// Evaluate `dst[i] in values` over 256 `u16` slots, restricted to `active`.
#[inline]
pub fn in_u16(
    tier: ColumnSimdTier,
    bytes: &[u8],
    active: [u64; 4],
    values: &[u16],
) -> [u64; 4] {
    debug_assert_eq!(bytes.len(), 512);
    if active == [0; 4] || values.is_empty() {
        return [0; 4];
    }
    eval_gated(
        tier,
        bytes,
        GateSpec {
            word_bytes: 128,
            threshold: THRESHOLD_U16,
        },
        active,
        |word, a| scalar::sparse_u16_word(word, a, |v| values.contains(&v)),
        |word| scalar::dense_u16_word(word, |v| values.contains(&v)),
        |word| dispatch_in_u16(tier, word, values),
    )
}

/// Evaluate `dst[i] == value` over 256 `u32` slots, restricted to `active`.
#[inline]
pub fn eq_u32(
    tier: ColumnSimdTier,
    bytes: &[u8],
    active: [u64; 4],
    value: u32,
) -> [u64; 4] {
    debug_assert_eq!(bytes.len(), 1024);
    if active == [0; 4] {
        return [0; 4];
    }
    eval_gated(
        tier,
        bytes,
        GateSpec {
            word_bytes: 256,
            threshold: THRESHOLD_U32,
        },
        active,
        |word, a| scalar::sparse_u32_word(word, a, |v| v == value),
        |word| scalar::dense_u32_word(word, |v| v == value),
        |word| dispatch_eq_u32(tier, word, value),
    )
}

/// Evaluate `dst[i] <op> value` over 256 `u32` slots, restricted to `active`.
#[inline]
pub fn cmp_u32(
    tier: ColumnSimdTier,
    bytes: &[u8],
    active: [u64; 4],
    op: CmpOp,
    value: u32,
) -> [u64; 4] {
    debug_assert_eq!(bytes.len(), 1024);
    if active == [0; 4] {
        return [0; 4];
    }
    eval_gated(
        tier,
        bytes,
        GateSpec {
            word_bytes: 256,
            threshold: THRESHOLD_U32,
        },
        active,
        |word, a| scalar::sparse_u32_word(word, a, |v| scalar::cmp_ord_matches(v.cmp(&value), op)),
        |word| scalar::dense_u32_word(word, |v| scalar::cmp_ord_matches(v.cmp(&value), op)),
        |word| dispatch_cmp_u32(tier, word, value, op),
    )
}

/// Evaluate `lo <= dst[i] <= hi` over 256 `u32` slots, restricted to `active`.
#[inline]
pub fn range_u32(
    tier: ColumnSimdTier,
    bytes: &[u8],
    active: [u64; 4],
    lo: u32,
    hi: u32,
) -> [u64; 4] {
    debug_assert_eq!(bytes.len(), 1024);
    if active == [0; 4] || lo > hi {
        return [0; 4];
    }
    eval_gated(
        tier,
        bytes,
        GateSpec {
            word_bytes: 256,
            threshold: THRESHOLD_U32,
        },
        active,
        |word, a| scalar::sparse_u32_word(word, a, |v| v >= lo && v <= hi),
        |word| scalar::dense_u32_word(word, |v| v >= lo && v <= hi),
        |word| dispatch_range_u32(tier, word, lo, hi),
    )
}

/// Evaluate `dst[i] in values` over 256 `u32` slots, restricted to `active`.
#[inline]
pub fn in_u32(
    tier: ColumnSimdTier,
    bytes: &[u8],
    active: [u64; 4],
    values: &[u32],
) -> [u64; 4] {
    debug_assert_eq!(bytes.len(), 1024);
    if active == [0; 4] || values.is_empty() {
        return [0; 4];
    }
    eval_gated(
        tier,
        bytes,
        GateSpec {
            word_bytes: 256,
            threshold: THRESHOLD_U32,
        },
        active,
        |word, a| scalar::sparse_u32_word(word, a, |v| values.contains(&v)),
        |word| scalar::dense_u32_word(word, |v| values.contains(&v)),
        |word| dispatch_in_u32(tier, word, values),
    )
}

// ============================================================================
// Wide kernels (full-width Int/Uint values and Float)
// ============================================================================

/// Evaluate `dst[i] == value` over 256 little-endian `i64` slots, restricted to `active`.
#[inline]
pub fn eq_i64(
    tier: ColumnSimdTier,
    bytes: &[u8],
    active: [u64; 4],
    value: i64,
) -> [u64; 4] {
    debug_assert_eq!(bytes.len(), 2048);
    if active == [0; 4] {
        return [0; 4];
    }
    eval_gated(
        tier,
        bytes,
        GateSpec {
            word_bytes: 512,
            threshold: THRESHOLD_WIDE,
        },
        active,
        |word, a| scalar::sparse_i64_word(word, a, |v| v == value),
        |word| scalar::dense_i64_word(word, |v| v == value),
        |word| dispatch_eq_i64(tier, word, value),
    )
}

/// Evaluate `dst[i] <op> value` over 256 little-endian `i64` slots, restricted to `active`.
#[inline]
pub fn cmp_i64(
    tier: ColumnSimdTier,
    bytes: &[u8],
    active: [u64; 4],
    op: CmpOp,
    value: i64,
) -> [u64; 4] {
    debug_assert_eq!(bytes.len(), 2048);
    if active == [0; 4] {
        return [0; 4];
    }
    eval_gated(
        tier,
        bytes,
        GateSpec {
            word_bytes: 512,
            threshold: THRESHOLD_WIDE,
        },
        active,
        |word, a| scalar::sparse_i64_word(word, a, |v| scalar::cmp_ord_matches(v.cmp(&value), op)),
        |word| scalar::dense_i64_word(word, |v| scalar::cmp_ord_matches(v.cmp(&value), op)),
        |word| dispatch_cmp_i64(tier, word, value, op),
    )
}

/// Evaluate `dst[i] in values` over 256 little-endian `i64` slots, restricted to `active`.
#[inline]
pub fn in_i64(
    tier: ColumnSimdTier,
    bytes: &[u8],
    active: [u64; 4],
    values: &[i64],
) -> [u64; 4] {
    debug_assert_eq!(bytes.len(), 2048);
    if active == [0; 4] || values.is_empty() {
        return [0; 4];
    }
    eval_gated(
        tier,
        bytes,
        GateSpec {
            word_bytes: 512,
            threshold: THRESHOLD_WIDE,
        },
        active,
        |word, a| scalar::sparse_i64_word(word, a, |v| values.contains(&v)),
        |word| scalar::dense_i64_word(word, |v| values.contains(&v)),
        |word| dispatch_in_i64(tier, word, values),
    )
}

/// Evaluate `dst[i] == value` over 256 little-endian `u64` slots, restricted to `active`.
#[inline]
pub fn eq_u64(
    tier: ColumnSimdTier,
    bytes: &[u8],
    active: [u64; 4],
    value: u64,
) -> [u64; 4] {
    debug_assert_eq!(bytes.len(), 2048);
    if active == [0; 4] {
        return [0; 4];
    }
    eval_gated(
        tier,
        bytes,
        GateSpec {
            word_bytes: 512,
            threshold: THRESHOLD_WIDE,
        },
        active,
        |word, a| scalar::sparse_u64_word(word, a, |v| v == value),
        |word| scalar::dense_u64_word(word, |v| v == value),
        |word| dispatch_eq_u64(tier, word, value),
    )
}

/// Evaluate `dst[i] <op> value` over 256 little-endian `u64` slots, restricted to `active`.
#[inline]
pub fn cmp_u64(
    tier: ColumnSimdTier,
    bytes: &[u8],
    active: [u64; 4],
    op: CmpOp,
    value: u64,
) -> [u64; 4] {
    debug_assert_eq!(bytes.len(), 2048);
    if active == [0; 4] {
        return [0; 4];
    }
    eval_gated(
        tier,
        bytes,
        GateSpec {
            word_bytes: 512,
            threshold: THRESHOLD_WIDE,
        },
        active,
        |word, a| scalar::sparse_u64_word(word, a, |v| scalar::cmp_ord_matches(v.cmp(&value), op)),
        |word| scalar::dense_u64_word(word, |v| scalar::cmp_ord_matches(v.cmp(&value), op)),
        |word| dispatch_cmp_u64(tier, word, value, op),
    )
}

/// Evaluate `dst[i] in values` over 256 little-endian `u64` slots, restricted to `active`.
#[inline]
pub fn in_u64(
    tier: ColumnSimdTier,
    bytes: &[u8],
    active: [u64; 4],
    values: &[u64],
) -> [u64; 4] {
    debug_assert_eq!(bytes.len(), 2048);
    if active == [0; 4] || values.is_empty() {
        return [0; 4];
    }
    eval_gated(
        tier,
        bytes,
        GateSpec {
            word_bytes: 512,
            threshold: THRESHOLD_WIDE,
        },
        active,
        |word, a| scalar::sparse_u64_word(word, a, |v| values.contains(&v)),
        |word| scalar::dense_u64_word(word, |v| values.contains(&v)),
        |word| dispatch_in_u64(tier, word, values),
    )
}

/// Evaluate IEEE ordered `dst[i] == value` over 256 little-endian `f64` slots, restricted to
/// `active` (`NaN` never matches; `-0.0 == +0.0`).
#[inline]
pub fn eq_f64(
    tier: ColumnSimdTier,
    bytes: &[u8],
    active: [u64; 4],
    value: f64,
) -> [u64; 4] {
    debug_assert_eq!(bytes.len(), 2048);
    if active == [0; 4] || value.is_nan() {
        return [0; 4];
    }
    eval_gated(
        tier,
        bytes,
        GateSpec {
            word_bytes: 512,
            threshold: THRESHOLD_WIDE,
        },
        active,
        |word, a| scalar::sparse_f64_word(word, a, |v| v == value),
        |word| scalar::dense_f64_word(word, |v| v == value),
        |word| dispatch_eq_f64(tier, word, value),
    )
}

/// Evaluate IEEE ordered `dst[i] <op> value` over 256 little-endian `f64` slots, restricted to
/// `active` (`NaN` never matches; `-0.0` and `+0.0` compare equal).
#[inline]
pub fn cmp_f64(
    tier: ColumnSimdTier,
    bytes: &[u8],
    active: [u64; 4],
    op: CmpOp,
    value: f64,
) -> [u64; 4] {
    debug_assert_eq!(bytes.len(), 2048);
    if active == [0; 4] || value.is_nan() {
        return [0; 4];
    }
    eval_gated(
        tier,
        bytes,
        GateSpec {
            word_bytes: 512,
            threshold: THRESHOLD_WIDE,
        },
        active,
        |word, a| {
            scalar::sparse_f64_word(word, a, |v| {
                v.partial_cmp(&value)
                    .is_some_and(|ord| scalar::cmp_ord_matches(ord, op))
            })
        },
        |word| {
            scalar::dense_f64_word(word, |v| {
                v.partial_cmp(&value)
                    .is_some_and(|ord| scalar::cmp_ord_matches(ord, op))
            })
        },
        |word| dispatch_cmp_f64(tier, word, value, op),
    )
}

/// Evaluate IEEE ordered `dst[i] in values` over 256 little-endian `f64` slots, restricted to
/// `active` (`NaN` operands never match).
#[inline]
pub fn in_f64(
    tier: ColumnSimdTier,
    bytes: &[u8],
    active: [u64; 4],
    values: &[f64],
) -> [u64; 4] {
    debug_assert_eq!(bytes.len(), 2048);
    let non_nan = values.iter().filter(|v| !v.is_nan()).count();
    if active == [0; 4] || non_nan == 0 {
        return [0; 4];
    }
    eval_gated(
        tier,
        bytes,
        GateSpec {
            word_bytes: 512,
            threshold: THRESHOLD_WIDE,
        },
        active,
        |word, a| {
            scalar::sparse_f64_word(word, a, |v| {
                !v.is_nan() && values.iter().any(|r| !r.is_nan() && v == *r)
            })
        },
        |word| {
            scalar::dense_f64_word(word, |v| {
                !v.is_nan() && values.iter().any(|r| !r.is_nan() && v == *r)
            })
        },
        |word| dispatch_in_f64(tier, word, values),
    )
}

#[cfg(test)]
mod tests;
