//! x86_64 AVX2 and AVX-512 word-level kernels for column filter evaluation.
//!
//! Every kernel evaluates one 64-slot mask word over a hoisted typed payload slice and returns
//! the 64-bit match mask. Active-candidate masking and sparse/dense gating happen in
//! [`super`].

use std::arch::x86_64::*;

use crate::column::CmpOp;

use super::ColumnSimdTier;

#[inline]
fn unreachable_tier() -> ! {
    unreachable!("scalar tier is handled before SIMD dispatch")
}

// ============================================================================
// AVX2 helpers and kernels
// ============================================================================

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_ymm(ptr: *const u8) -> __m256i {
    unsafe { _mm256_loadu_si256(ptr as *const __m256i) }
}

#[inline]
fn compress_even_bits(mut x: u32) -> u32 {
    x &= 0x5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333;
    x = (x | (x >> 2)) & 0x0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF;
    (x | (x >> 8)) & 0x0000_FFFF
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn mask_u8_avx2(cmp: __m256i) -> u32 {
    _mm256_movemask_epi8(cmp) as u32
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn mask_u16_avx2(cmp: __m256i) -> u32 {
    compress_even_bits(_mm256_movemask_epi8(cmp) as u32)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn mask_u32_avx2(cmp: __m256i) -> u32 {
    (_mm256_movemask_ps(_mm256_castsi256_ps(cmp)) as u32) & 0xFF
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn mask_u64_avx2(cmp: __m256i) -> u32 {
    (_mm256_movemask_pd(_mm256_castsi256_pd(cmp)) as u32) & 0xF
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cmp_u8_vec_avx2(v: __m256i, rhs: __m256i, op: CmpOp) -> u32 {
    let sign = _mm256_set1_epi8(i8::MIN);
    let sv = _mm256_xor_si256(v, sign);
    let sr = _mm256_xor_si256(rhs, sign);
    match op {
        CmpOp::Lt => unsafe { mask_u8_avx2(_mm256_cmpgt_epi8(sr, sv)) },
        CmpOp::Lte => !unsafe { mask_u8_avx2(_mm256_cmpgt_epi8(sv, sr)) },
        CmpOp::Gt => unsafe { mask_u8_avx2(_mm256_cmpgt_epi8(sv, sr)) },
        CmpOp::Gte => !unsafe { mask_u8_avx2(_mm256_cmpgt_epi8(sr, sv)) },
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cmp_u16_vec_avx2(v: __m256i, rhs: __m256i, op: CmpOp) -> u32 {
    let sign = _mm256_set1_epi16(i16::MIN);
    let sv = _mm256_xor_si256(v, sign);
    let sr = _mm256_xor_si256(rhs, sign);
    match op {
        CmpOp::Lt => unsafe { mask_u16_avx2(_mm256_cmpgt_epi16(sr, sv)) },
        CmpOp::Lte => !unsafe { mask_u16_avx2(_mm256_cmpgt_epi16(sv, sr)) } & 0xFFFF,
        CmpOp::Gt => unsafe { mask_u16_avx2(_mm256_cmpgt_epi16(sv, sr)) },
        CmpOp::Gte => !unsafe { mask_u16_avx2(_mm256_cmpgt_epi16(sr, sv)) } & 0xFFFF,
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cmp_u32_vec_avx2(v: __m256i, rhs: __m256i, op: CmpOp) -> u32 {
    let sign = _mm256_set1_epi32(i32::MIN);
    let sv = _mm256_xor_si256(v, sign);
    let sr = _mm256_xor_si256(rhs, sign);
    match op {
        CmpOp::Lt => unsafe { mask_u32_avx2(_mm256_cmpgt_epi32(sr, sv)) },
        CmpOp::Lte => !unsafe { mask_u32_avx2(_mm256_cmpgt_epi32(sv, sr)) } & 0xFF,
        CmpOp::Gt => unsafe { mask_u32_avx2(_mm256_cmpgt_epi32(sv, sr)) },
        CmpOp::Gte => !unsafe { mask_u32_avx2(_mm256_cmpgt_epi32(sr, sv)) } & 0xFF,
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cmp_i64_vec_avx2(v: __m256i, rhs: __m256i, op: CmpOp) -> u32 {
    match op {
        CmpOp::Lt => unsafe { mask_u64_avx2(_mm256_cmpgt_epi64(rhs, v)) },
        CmpOp::Lte => !unsafe { mask_u64_avx2(_mm256_cmpgt_epi64(v, rhs)) } & 0xF,
        CmpOp::Gt => unsafe { mask_u64_avx2(_mm256_cmpgt_epi64(v, rhs)) },
        CmpOp::Gte => !unsafe { mask_u64_avx2(_mm256_cmpgt_epi64(rhs, v)) } & 0xF,
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cmp_u64_vec_avx2(v: __m256i, rhs: __m256i, op: CmpOp) -> u32 {
    let sign = _mm256_set1_epi64x(i64::MIN);
    let sv = _mm256_xor_si256(v, sign);
    let sr = _mm256_xor_si256(rhs, sign);
    unsafe { cmp_i64_vec_avx2(sv, sr, op) }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cmp_f64_vec_avx2<const IMM: i32>(v: __m256d, rhs: __m256d) -> u32 {
    (_mm256_movemask_pd(_mm256_cmp_pd::<IMM>(v, rhs)) as u32) & 0xF
}

#[target_feature(enable = "avx2")]
unsafe fn eq_u8_word_avx2(bytes: &[u8], value: u8) -> u64 {
    let rhs = _mm256_set1_epi8(value as i8);
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..2 {
        let v = unsafe { load_ymm(ptr.add(chunk * 32)) };
        let m = unsafe { mask_u8_avx2(_mm256_cmpeq_epi8(v, rhs)) } as u64;
        out |= m << (chunk * 32);
    }
    out
}

#[target_feature(enable = "avx2")]
unsafe fn cmp_u8_word_avx2(bytes: &[u8], value: u8, op: CmpOp) -> u64 {
    let rhs = _mm256_set1_epi8(value as i8);
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..2 {
        let v = unsafe { load_ymm(ptr.add(chunk * 32)) };
        let m = unsafe { cmp_u8_vec_avx2(v, rhs, op) } as u64;
        out |= m << (chunk * 32);
    }
    out
}

#[target_feature(enable = "avx2")]
unsafe fn range_u8_word_avx2(bytes: &[u8], lo: u8, hi: u8) -> u64 {
    let lo_v = _mm256_set1_epi8(lo as i8);
    let span = hi.wrapping_sub(lo);
    let span_v = _mm256_set1_epi8(span as i8);
    let sign = _mm256_set1_epi8(i8::MIN);
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..2 {
        let v = unsafe { load_ymm(ptr.add(chunk * 32)) };
        let sub = _mm256_sub_epi8(v, lo_v);
        let s = _mm256_xor_si256(sub, sign);
        let sp = _mm256_xor_si256(span_v, sign);
        let le = !unsafe { mask_u8_avx2(_mm256_cmpgt_epi8(s, sp)) };
        out |= (le as u64 & 0xFFFF_FFFF) << (chunk * 32);
    }
    out
}

#[target_feature(enable = "avx2")]
unsafe fn in_u8_word_avx2(bytes: &[u8], values: &[u8]) -> u64 {
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..2 {
        let v = unsafe { load_ymm(ptr.add(chunk * 32)) };
        let mut acc = _mm256_setzero_si256();
        for &value in values {
            let rhs = _mm256_set1_epi8(value as i8);
            acc = _mm256_or_si256(acc, _mm256_cmpeq_epi8(v, rhs));
        }
        let m = unsafe { mask_u8_avx2(acc) } as u64;
        out |= m << (chunk * 32);
    }
    out
}

#[target_feature(enable = "avx2")]
unsafe fn eq_u16_word_avx2(bytes: &[u8], value: u16) -> u64 {
    let rhs = _mm256_set1_epi16(value as i16);
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..4 {
        let v = unsafe { load_ymm(ptr.add(chunk * 32)) };
        let m = unsafe { mask_u16_avx2(_mm256_cmpeq_epi16(v, rhs)) } as u64;
        out |= m << (chunk * 16);
    }
    out
}

#[target_feature(enable = "avx2")]
unsafe fn cmp_u16_word_avx2(bytes: &[u8], value: u16, op: CmpOp) -> u64 {
    let rhs = _mm256_set1_epi16(value as i16);
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..4 {
        let v = unsafe { load_ymm(ptr.add(chunk * 32)) };
        let m = unsafe { cmp_u16_vec_avx2(v, rhs, op) } as u64;
        out |= m << (chunk * 16);
    }
    out
}

#[target_feature(enable = "avx2")]
unsafe fn range_u16_word_avx2(bytes: &[u8], lo: u16, hi: u16) -> u64 {
    let lo_v = _mm256_set1_epi16(lo as i16);
    let span_v = _mm256_set1_epi16(hi.wrapping_sub(lo) as i16);
    let sign = _mm256_set1_epi16(i16::MIN);
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..4 {
        let v = unsafe { load_ymm(ptr.add(chunk * 32)) };
        let sub = _mm256_sub_epi16(v, lo_v);
        let s = _mm256_xor_si256(sub, sign);
        let sp = _mm256_xor_si256(span_v, sign);
        let m = !unsafe { mask_u16_avx2(_mm256_cmpgt_epi16(s, sp)) } & 0xFFFF;
        out |= (m as u64) << (chunk * 16);
    }
    out
}

#[target_feature(enable = "avx2")]
unsafe fn in_u16_word_avx2(bytes: &[u8], values: &[u16]) -> u64 {
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..4 {
        let v = unsafe { load_ymm(ptr.add(chunk * 32)) };
        let mut acc = _mm256_setzero_si256();
        for &value in values {
            let rhs = _mm256_set1_epi16(value as i16);
            acc = _mm256_or_si256(acc, _mm256_cmpeq_epi16(v, rhs));
        }
        let m = unsafe { mask_u16_avx2(acc) } as u64;
        out |= m << (chunk * 16);
    }
    out
}

#[target_feature(enable = "avx2")]
unsafe fn eq_u32_word_avx2(bytes: &[u8], value: u32) -> u64 {
    let rhs = _mm256_set1_epi32(value as i32);
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..8 {
        let v = unsafe { load_ymm(ptr.add(chunk * 32)) };
        let m = unsafe { mask_u32_avx2(_mm256_cmpeq_epi32(v, rhs)) } as u64;
        out |= m << (chunk * 8);
    }
    out
}

#[target_feature(enable = "avx2")]
unsafe fn cmp_u32_word_avx2(bytes: &[u8], value: u32, op: CmpOp) -> u64 {
    let rhs = _mm256_set1_epi32(value as i32);
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..8 {
        let v = unsafe { load_ymm(ptr.add(chunk * 32)) };
        let m = unsafe { cmp_u32_vec_avx2(v, rhs, op) } as u64;
        out |= m << (chunk * 8);
    }
    out
}

#[target_feature(enable = "avx2")]
unsafe fn range_u32_word_avx2(bytes: &[u8], lo: u32, hi: u32) -> u64 {
    let lo_v = _mm256_set1_epi32(lo as i32);
    let span_v = _mm256_set1_epi32(hi.wrapping_sub(lo) as i32);
    let sign = _mm256_set1_epi32(i32::MIN);
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..8 {
        let v = unsafe { load_ymm(ptr.add(chunk * 32)) };
        let sub = _mm256_sub_epi32(v, lo_v);
        let s = _mm256_xor_si256(sub, sign);
        let sp = _mm256_xor_si256(span_v, sign);
        let m = !unsafe { mask_u32_avx2(_mm256_cmpgt_epi32(s, sp)) } & 0xFF;
        out |= (m as u64) << (chunk * 8);
    }
    out
}

#[target_feature(enable = "avx2")]
unsafe fn in_u32_word_avx2(bytes: &[u8], values: &[u32]) -> u64 {
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..8 {
        let v = unsafe { load_ymm(ptr.add(chunk * 32)) };
        let mut acc = _mm256_setzero_si256();
        for &value in values {
            let rhs = _mm256_set1_epi32(value as i32);
            acc = _mm256_or_si256(acc, _mm256_cmpeq_epi32(v, rhs));
        }
        let m = unsafe { mask_u32_avx2(acc) } as u64;
        out |= m << (chunk * 8);
    }
    out
}

#[target_feature(enable = "avx2")]
unsafe fn eq_i64_word_avx2(bytes: &[u8], value: i64) -> u64 {
    let rhs = _mm256_set1_epi64x(value);
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..16 {
        let v = unsafe { load_ymm(ptr.add(chunk * 32)) };
        let m = unsafe { mask_u64_avx2(_mm256_cmpeq_epi64(v, rhs)) } as u64;
        out |= m << (chunk * 4);
    }
    out
}

#[target_feature(enable = "avx2")]
unsafe fn cmp_i64_word_avx2(bytes: &[u8], value: i64, op: CmpOp) -> u64 {
    let rhs = _mm256_set1_epi64x(value);
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..16 {
        let v = unsafe { load_ymm(ptr.add(chunk * 32)) };
        let m = unsafe { cmp_i64_vec_avx2(v, rhs, op) } as u64;
        out |= m << (chunk * 4);
    }
    out
}

#[target_feature(enable = "avx2")]
unsafe fn in_i64_word_avx2(bytes: &[u8], values: &[i64]) -> u64 {
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..16 {
        let v = unsafe { load_ymm(ptr.add(chunk * 32)) };
        let mut acc = _mm256_setzero_si256();
        for &value in values {
            let rhs = _mm256_set1_epi64x(value);
            acc = _mm256_or_si256(acc, _mm256_cmpeq_epi64(v, rhs));
        }
        let m = unsafe { mask_u64_avx2(acc) } as u64;
        out |= m << (chunk * 4);
    }
    out
}

#[target_feature(enable = "avx2")]
unsafe fn eq_u64_word_avx2(bytes: &[u8], value: u64) -> u64 {
    unsafe { eq_i64_word_avx2(bytes, value as i64) }
}

#[target_feature(enable = "avx2")]
unsafe fn cmp_u64_word_avx2(bytes: &[u8], value: u64, op: CmpOp) -> u64 {
    let rhs = _mm256_set1_epi64x(value as i64);
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..16 {
        let v = unsafe { load_ymm(ptr.add(chunk * 32)) };
        let m = unsafe { cmp_u64_vec_avx2(v, rhs, op) } as u64;
        out |= m << (chunk * 4);
    }
    out
}

#[target_feature(enable = "avx2")]
unsafe fn in_u64_word_avx2(bytes: &[u8], values: &[u64]) -> u64 {
    unsafe { in_i64_word_avx2(bytes, std::slice::from_raw_parts(values.as_ptr() as *const i64, values.len())) }
}

#[target_feature(enable = "avx2")]
unsafe fn eq_f64_word_avx2(bytes: &[u8], value: f64) -> u64 {
    let rhs = _mm256_set1_pd(value);
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..16 {
        let v = unsafe { _mm256_loadu_pd(ptr.add(chunk * 32) as *const f64) };
        let m = unsafe { cmp_f64_vec_avx2::<_CMP_EQ_OQ>(v, rhs) } as u64;
        out |= m << (chunk * 4);
    }
    out
}

#[target_feature(enable = "avx2")]
unsafe fn cmp_f64_word_avx2(bytes: &[u8], value: f64, op: CmpOp) -> u64 {
    let rhs = _mm256_set1_pd(value);
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..16 {
        let v = unsafe { _mm256_loadu_pd(ptr.add(chunk * 32) as *const f64) };
        let m = match op {
            CmpOp::Lt => unsafe { cmp_f64_vec_avx2::<_CMP_LT_OQ>(v, rhs) },
            CmpOp::Lte => unsafe { cmp_f64_vec_avx2::<_CMP_LE_OQ>(v, rhs) },
            CmpOp::Gt => unsafe { cmp_f64_vec_avx2::<_CMP_GT_OQ>(v, rhs) },
            CmpOp::Gte => unsafe { cmp_f64_vec_avx2::<_CMP_GE_OQ>(v, rhs) },
        } as u64;
        out |= m << (chunk * 4);
    }
    out
}

#[target_feature(enable = "avx2")]
unsafe fn in_f64_word_avx2(bytes: &[u8], values: &[f64]) -> u64 {
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..16 {
        let v = unsafe { _mm256_loadu_pd(ptr.add(chunk * 32) as *const f64) };
        let mut acc = _mm256_setzero_pd();
        for &value in values {
            let rhs = _mm256_set1_pd(value);
            acc = _mm256_or_pd(acc, _mm256_cmp_pd::<_CMP_EQ_OQ>(v, rhs));
        }
        let m = (_mm256_movemask_pd(acc) as u32 & 0xF) as u64;
        out |= m << (chunk * 4);
    }
    out
}

// ============================================================================
// AVX-512 helpers and kernels
// ============================================================================

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load_zmm(ptr: *const u8) -> __m512i {
    unsafe { _mm512_loadu_si512(ptr as *const __m512i) }
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn load_zmm_pd(ptr: *const u8) -> __m512d {
    unsafe { _mm512_loadu_pd(ptr as *const f64) }
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn cmp_u8_imm_avx512<const IMM: i32>(bytes: &[u8], value: u8) -> u64 {
    let v = unsafe { load_zmm(bytes.as_ptr()) };
    let rhs = _mm512_set1_epi8(value as i8);
    _mm512_cmp_epu8_mask::<IMM>(v, rhs)
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn eq_u8_word_avx512(bytes: &[u8], value: u8) -> u64 {
    unsafe { cmp_u8_imm_avx512::<_MM_CMPINT_EQ>(bytes, value) }
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn cmp_u8_word_avx512(bytes: &[u8], value: u8, op: CmpOp) -> u64 {
    match op {
        CmpOp::Lt => unsafe { cmp_u8_imm_avx512::<_MM_CMPINT_LT>(bytes, value) },
        CmpOp::Lte => unsafe { cmp_u8_imm_avx512::<_MM_CMPINT_LE>(bytes, value) },
        CmpOp::Gt => unsafe { cmp_u8_imm_avx512::<_MM_CMPINT_NLE>(bytes, value) },
        CmpOp::Gte => unsafe { cmp_u8_imm_avx512::<_MM_CMPINT_NLT>(bytes, value) },
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn range_u8_word_avx512(bytes: &[u8], lo: u8, hi: u8) -> u64 {
    let v = unsafe { load_zmm(bytes.as_ptr()) };
    let sub = _mm512_sub_epi8(v, _mm512_set1_epi8(lo as i8));
    let span = _mm512_set1_epi8(hi.wrapping_sub(lo) as i8);
    _mm512_cmp_epu8_mask::<_MM_CMPINT_LE>(sub, span)
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn in_u8_word_avx512(bytes: &[u8], values: &[u8]) -> u64 {
    let v = unsafe { load_zmm(bytes.as_ptr()) };
    let mut m = 0u64;
    for &value in values {
        m |= _mm512_cmp_epu8_mask::<_MM_CMPINT_EQ>(v, _mm512_set1_epi8(value as i8));
    }
    m
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn cmp_u16_imm_avx512<const IMM: i32>(bytes: &[u8], value: u16) -> u64 {
    let rhs = _mm512_set1_epi16(value as i16);
    let ptr = bytes.as_ptr();
    let v0 = unsafe { load_zmm(ptr) };
    let v1 = unsafe { load_zmm(ptr.add(64)) };
    let m0 = _mm512_cmp_epu16_mask::<IMM>(v0, rhs) as u64;
    let m1 = _mm512_cmp_epu16_mask::<IMM>(v1, rhs) as u64;
    (m0 & 0xFFFF_FFFF) | (m1 << 32)
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn eq_u16_word_avx512(bytes: &[u8], value: u16) -> u64 {
    unsafe { cmp_u16_imm_avx512::<_MM_CMPINT_EQ>(bytes, value) }
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn cmp_u16_word_avx512(bytes: &[u8], value: u16, op: CmpOp) -> u64 {
    match op {
        CmpOp::Lt => unsafe { cmp_u16_imm_avx512::<_MM_CMPINT_LT>(bytes, value) },
        CmpOp::Lte => unsafe { cmp_u16_imm_avx512::<_MM_CMPINT_LE>(bytes, value) },
        CmpOp::Gt => unsafe { cmp_u16_imm_avx512::<_MM_CMPINT_NLE>(bytes, value) },
        CmpOp::Gte => unsafe { cmp_u16_imm_avx512::<_MM_CMPINT_NLT>(bytes, value) },
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn range_u16_word_avx512(bytes: &[u8], lo: u16, hi: u16) -> u64 {
    let lo_v = _mm512_set1_epi16(lo as i16);
    let span = _mm512_set1_epi16(hi.wrapping_sub(lo) as i16);
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..2 {
        let v = unsafe { load_zmm(ptr.add(chunk * 64)) };
        let sub = _mm512_sub_epi16(v, lo_v);
        let m = _mm512_cmp_epu16_mask::<_MM_CMPINT_LE>(sub, span) as u64;
        out |= (m & 0xFFFF_FFFF) << (chunk * 32);
    }
    out
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn in_u16_word_avx512(bytes: &[u8], values: &[u16]) -> u64 {
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..2 {
        let v = unsafe { load_zmm(ptr.add(chunk * 64)) };
        let mut m = 0u64;
        for &value in values {
            m |= _mm512_cmp_epu16_mask::<_MM_CMPINT_EQ>(v, _mm512_set1_epi16(value as i16)) as u64;
        }
        out |= (m & 0xFFFF_FFFF) << (chunk * 32);
    }
    out
}

#[target_feature(enable = "avx512f")]
unsafe fn cmp_u32_imm_avx512<const IMM: i32>(bytes: &[u8], value: u32) -> u64 {
    let rhs = _mm512_set1_epi32(value as i32);
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..4 {
        let v = unsafe { load_zmm(ptr.add(chunk * 64)) };
        let m = _mm512_cmp_epu32_mask::<IMM>(v, rhs) as u64;
        out |= (m & 0xFFFF) << (chunk * 16);
    }
    out
}

#[target_feature(enable = "avx512f")]
unsafe fn eq_u32_word_avx512(bytes: &[u8], value: u32) -> u64 {
    unsafe { cmp_u32_imm_avx512::<_MM_CMPINT_EQ>(bytes, value) }
}

#[target_feature(enable = "avx512f")]
unsafe fn cmp_u32_word_avx512(bytes: &[u8], value: u32, op: CmpOp) -> u64 {
    match op {
        CmpOp::Lt => unsafe { cmp_u32_imm_avx512::<_MM_CMPINT_LT>(bytes, value) },
        CmpOp::Lte => unsafe { cmp_u32_imm_avx512::<_MM_CMPINT_LE>(bytes, value) },
        CmpOp::Gt => unsafe { cmp_u32_imm_avx512::<_MM_CMPINT_NLE>(bytes, value) },
        CmpOp::Gte => unsafe { cmp_u32_imm_avx512::<_MM_CMPINT_NLT>(bytes, value) },
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn range_u32_word_avx512(bytes: &[u8], lo: u32, hi: u32) -> u64 {
    let lo_v = _mm512_set1_epi32(lo as i32);
    let span = _mm512_set1_epi32(hi.wrapping_sub(lo) as i32);
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..4 {
        let v = unsafe { load_zmm(ptr.add(chunk * 64)) };
        let sub = _mm512_sub_epi32(v, lo_v);
        let m = _mm512_cmp_epu32_mask::<_MM_CMPINT_LE>(sub, span) as u64;
        out |= (m & 0xFFFF) << (chunk * 16);
    }
    out
}

#[target_feature(enable = "avx512f")]
unsafe fn in_u32_word_avx512(bytes: &[u8], values: &[u32]) -> u64 {
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..4 {
        let v = unsafe { load_zmm(ptr.add(chunk * 64)) };
        let mut m = 0u64;
        for &value in values {
            m |= _mm512_cmp_epu32_mask::<_MM_CMPINT_EQ>(v, _mm512_set1_epi32(value as i32)) as u64;
        }
        out |= (m & 0xFFFF) << (chunk * 16);
    }
    out
}

#[target_feature(enable = "avx512f")]
unsafe fn cmp_i64_imm_avx512<const IMM: i32>(bytes: &[u8], value: i64) -> u64 {
    let rhs = _mm512_set1_epi64(value);
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..8 {
        let v = unsafe { load_zmm(ptr.add(chunk * 64)) };
        let m = _mm512_cmp_epi64_mask::<IMM>(v, rhs) as u64;
        out |= (m & 0xFF) << (chunk * 8);
    }
    out
}

#[target_feature(enable = "avx512f")]
unsafe fn eq_i64_word_avx512(bytes: &[u8], value: i64) -> u64 {
    unsafe { cmp_i64_imm_avx512::<_MM_CMPINT_EQ>(bytes, value) }
}

#[target_feature(enable = "avx512f")]
unsafe fn cmp_i64_word_avx512(bytes: &[u8], value: i64, op: CmpOp) -> u64 {
    match op {
        CmpOp::Lt => unsafe { cmp_i64_imm_avx512::<_MM_CMPINT_LT>(bytes, value) },
        CmpOp::Lte => unsafe { cmp_i64_imm_avx512::<_MM_CMPINT_LE>(bytes, value) },
        CmpOp::Gt => unsafe { cmp_i64_imm_avx512::<_MM_CMPINT_NLE>(bytes, value) },
        CmpOp::Gte => unsafe { cmp_i64_imm_avx512::<_MM_CMPINT_NLT>(bytes, value) },
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn in_i64_word_avx512(bytes: &[u8], values: &[i64]) -> u64 {
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..8 {
        let v = unsafe { load_zmm(ptr.add(chunk * 64)) };
        let mut m = 0u64;
        for &value in values {
            m |= _mm512_cmp_epi64_mask::<_MM_CMPINT_EQ>(v, _mm512_set1_epi64(value)) as u64;
        }
        out |= (m & 0xFF) << (chunk * 8);
    }
    out
}

#[target_feature(enable = "avx512f")]
unsafe fn cmp_u64_imm_avx512<const IMM: i32>(bytes: &[u8], value: u64) -> u64 {
    let rhs = _mm512_set1_epi64(value as i64);
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..8 {
        let v = unsafe { load_zmm(ptr.add(chunk * 64)) };
        let m = _mm512_cmp_epu64_mask::<IMM>(v, rhs) as u64;
        out |= (m & 0xFF) << (chunk * 8);
    }
    out
}

#[target_feature(enable = "avx512f")]
unsafe fn eq_u64_word_avx512(bytes: &[u8], value: u64) -> u64 {
    unsafe { cmp_u64_imm_avx512::<_MM_CMPINT_EQ>(bytes, value) }
}

#[target_feature(enable = "avx512f")]
unsafe fn cmp_u64_word_avx512(bytes: &[u8], value: u64, op: CmpOp) -> u64 {
    match op {
        CmpOp::Lt => unsafe { cmp_u64_imm_avx512::<_MM_CMPINT_LT>(bytes, value) },
        CmpOp::Lte => unsafe { cmp_u64_imm_avx512::<_MM_CMPINT_LE>(bytes, value) },
        CmpOp::Gt => unsafe { cmp_u64_imm_avx512::<_MM_CMPINT_NLE>(bytes, value) },
        CmpOp::Gte => unsafe { cmp_u64_imm_avx512::<_MM_CMPINT_NLT>(bytes, value) },
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn in_u64_word_avx512(bytes: &[u8], values: &[u64]) -> u64 {
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..8 {
        let v = unsafe { load_zmm(ptr.add(chunk * 64)) };
        let mut m = 0u64;
        for &value in values {
            m |= _mm512_cmp_epu64_mask::<_MM_CMPINT_EQ>(v, _mm512_set1_epi64(value as i64)) as u64;
        }
        out |= (m & 0xFF) << (chunk * 8);
    }
    out
}

#[target_feature(enable = "avx512f")]
unsafe fn cmp_f64_imm_avx512<const IMM: i32>(bytes: &[u8], value: f64) -> u64 {
    let rhs = _mm512_set1_pd(value);
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..8 {
        let v = unsafe { load_zmm_pd(ptr.add(chunk * 64)) };
        let m = _mm512_cmp_pd_mask::<IMM>(v, rhs) as u64;
        out |= (m & 0xFF) << (chunk * 8);
    }
    out
}

#[target_feature(enable = "avx512f")]
unsafe fn eq_f64_word_avx512(bytes: &[u8], value: f64) -> u64 {
    unsafe { cmp_f64_imm_avx512::<_CMP_EQ_OQ>(bytes, value) }
}

#[target_feature(enable = "avx512f")]
unsafe fn cmp_f64_word_avx512(bytes: &[u8], value: f64, op: CmpOp) -> u64 {
    match op {
        CmpOp::Lt => unsafe { cmp_f64_imm_avx512::<_CMP_LT_OQ>(bytes, value) },
        CmpOp::Lte => unsafe { cmp_f64_imm_avx512::<_CMP_LE_OQ>(bytes, value) },
        CmpOp::Gt => unsafe { cmp_f64_imm_avx512::<_CMP_GT_OQ>(bytes, value) },
        CmpOp::Gte => unsafe { cmp_f64_imm_avx512::<_CMP_GE_OQ>(bytes, value) },
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn in_f64_word_avx512(bytes: &[u8], values: &[f64]) -> u64 {
    let ptr = bytes.as_ptr();
    let mut out = 0u64;
    for chunk in 0..8 {
        let v = unsafe { load_zmm_pd(ptr.add(chunk * 64)) };
        let mut m = 0u64;
        for &value in values {
            m |= _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(v, _mm512_set1_pd(value)) as u64;
        }
        out |= (m & 0xFF) << (chunk * 8);
    }
    out
}

// ============================================================================
// Tier dispatch (AVX-512 vs AVX2)
// ============================================================================

macro_rules! define_dispatch {
    ($name:ident, $avx512:ident, $avx2:ident, $($arg:ident : $ty:ty),*) => {
        #[inline]
        pub(super) unsafe fn $name(
            tier: ColumnSimdTier,
            bytes: &[u8],
            $($arg: $ty),*
        ) -> u64 {
            match tier {
                ColumnSimdTier::Avx512 => unsafe { $avx512(bytes, $($arg),*) },
                ColumnSimdTier::Avx2 => unsafe { $avx2(bytes, $($arg),*) },
                _ => unreachable_tier(),
            }
        }
    };
}

define_dispatch!(eq_u8_word, eq_u8_word_avx512, eq_u8_word_avx2, value: u8);
define_dispatch!(cmp_u8_word, cmp_u8_word_avx512, cmp_u8_word_avx2, value: u8, op: CmpOp);
define_dispatch!(range_u8_word, range_u8_word_avx512, range_u8_word_avx2, lo: u8, hi: u8);
define_dispatch!(in_u8_word, in_u8_word_avx512, in_u8_word_avx2, values: &[u8]);

define_dispatch!(eq_u16_word, eq_u16_word_avx512, eq_u16_word_avx2, value: u16);
define_dispatch!(cmp_u16_word, cmp_u16_word_avx512, cmp_u16_word_avx2, value: u16, op: CmpOp);
define_dispatch!(range_u16_word, range_u16_word_avx512, range_u16_word_avx2, lo: u16, hi: u16);
define_dispatch!(in_u16_word, in_u16_word_avx512, in_u16_word_avx2, values: &[u16]);

define_dispatch!(eq_u32_word, eq_u32_word_avx512, eq_u32_word_avx2, value: u32);
define_dispatch!(cmp_u32_word, cmp_u32_word_avx512, cmp_u32_word_avx2, value: u32, op: CmpOp);
define_dispatch!(range_u32_word, range_u32_word_avx512, range_u32_word_avx2, lo: u32, hi: u32);
define_dispatch!(in_u32_word, in_u32_word_avx512, in_u32_word_avx2, values: &[u32]);

define_dispatch!(eq_i64_word, eq_i64_word_avx512, eq_i64_word_avx2, value: i64);
define_dispatch!(cmp_i64_word, cmp_i64_word_avx512, cmp_i64_word_avx2, value: i64, op: CmpOp);
define_dispatch!(in_i64_word, in_i64_word_avx512, in_i64_word_avx2, values: &[i64]);

define_dispatch!(eq_u64_word, eq_u64_word_avx512, eq_u64_word_avx2, value: u64);
define_dispatch!(cmp_u64_word, cmp_u64_word_avx512, cmp_u64_word_avx2, value: u64, op: CmpOp);
define_dispatch!(in_u64_word, in_u64_word_avx512, in_u64_word_avx2, values: &[u64]);

define_dispatch!(eq_f64_word, eq_f64_word_avx512, eq_f64_word_avx2, value: f64);
define_dispatch!(cmp_f64_word, cmp_f64_word_avx512, cmp_f64_word_avx2, value: f64, op: CmpOp);
define_dispatch!(in_f64_word, in_f64_word_avx512, in_f64_word_avx2, values: &[f64]);
