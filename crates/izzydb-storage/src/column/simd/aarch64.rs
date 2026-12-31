//! AArch64 NEON word-level kernels for column filter evaluation.
//!
//! Every kernel evaluates one 64-slot mask word over a hoisted typed payload slice and returns
//! the 64-bit match mask. Active-candidate masking and sparse/dense gating happen in
//! [`super`].

use std::arch::aarch64::*;

use crate::column::CmpOp;

#[inline]
fn pack_lsb_bytes_64(x: u64) -> u8 {
    ((x & 0x0101_0101_0101_0101).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
}

#[inline]
fn pack_lsb_u16_lanes(x: u64) -> u8 {
    (((x & 0x0001_0001_0001_0001).wrapping_mul(0x0100_0200_0400_0800) >> 56) as u8) & 0x0F
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn pack_u8x16(m: uint8x16_t) -> u16 {
    let words = vreinterpretq_u64_u8(m);
    let lo = pack_lsb_bytes_64(vgetq_lane_u64::<0>(words));
    let hi = pack_lsb_bytes_64(vgetq_lane_u64::<1>(words));
    (lo as u16) | ((hi as u16) << 8)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn pack_u16x8(m: uint16x8_t) -> u8 {
    let bits = vandq_u16(m, vdupq_n_u16(1));
    let w = vreinterpretq_u64_u16(bits);
    let lo = pack_lsb_u16_lanes(vgetq_lane_u64::<0>(w));
    let hi = pack_lsb_u16_lanes(vgetq_lane_u64::<1>(w));
    lo | (hi << 4)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn pack_u32x4(m: uint32x4_t) -> u8 {
    let bits = vshrn_n_u32::<16>(m);
    let x = vget_lane_u64::<0>(vreinterpret_u64_u16(bits));
    pack_lsb_u16_lanes(x)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn pack_u64x2(m: uint64x2_t) -> u64 {
    let lo = (vgetq_lane_u64::<0>(m) >> 63) & 1;
    let hi = (vgetq_lane_u64::<1>(m) >> 63) & 1;
    lo | (hi << 1)
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn cmp_u8_vec_neon(v: uint8x16_t, rhs: uint8x16_t, op: CmpOp) -> uint8x16_t {
    match op {
        CmpOp::Lt => vcltq_u8(v, rhs),
        CmpOp::Lte => vcleq_u8(v, rhs),
        CmpOp::Gt => vcgtq_u8(v, rhs),
        CmpOp::Gte => vcgeq_u8(v, rhs),
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn cmp_u16_vec_neon(v: uint16x8_t, rhs: uint16x8_t, op: CmpOp) -> uint16x8_t {
    match op {
        CmpOp::Lt => vcltq_u16(v, rhs),
        CmpOp::Lte => vcleq_u16(v, rhs),
        CmpOp::Gt => vcgtq_u16(v, rhs),
        CmpOp::Gte => vcgeq_u16(v, rhs),
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn cmp_u32_vec_neon(v: uint32x4_t, rhs: uint32x4_t, op: CmpOp) -> uint32x4_t {
    match op {
        CmpOp::Lt => vcltq_u32(v, rhs),
        CmpOp::Lte => vcleq_u32(v, rhs),
        CmpOp::Gt => vcgtq_u32(v, rhs),
        CmpOp::Gte => vcgeq_u32(v, rhs),
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn cmp_i64_vec_neon(v: int64x2_t, rhs: int64x2_t, op: CmpOp) -> uint64x2_t {
    match op {
        CmpOp::Lt => vcltq_s64(v, rhs),
        CmpOp::Lte => vcleq_s64(v, rhs),
        CmpOp::Gt => vcgtq_s64(v, rhs),
        CmpOp::Gte => vcgeq_s64(v, rhs),
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn cmp_u64_vec_neon(v: uint64x2_t, rhs: uint64x2_t, op: CmpOp) -> uint64x2_t {
    match op {
        CmpOp::Lt => vcltq_u64(v, rhs),
        CmpOp::Lte => vcleq_u64(v, rhs),
        CmpOp::Gt => vcgtq_u64(v, rhs),
        CmpOp::Gte => vcgeq_u64(v, rhs),
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn cmp_f64_vec_neon(v: float64x2_t, rhs: float64x2_t, op: CmpOp) -> uint64x2_t {
    match op {
        CmpOp::Lt => vcltq_f64(v, rhs),
        CmpOp::Lte => vcleq_f64(v, rhs),
        CmpOp::Gt => vcgtq_f64(v, rhs),
        CmpOp::Gte => vcgeq_f64(v, rhs),
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn eq_u8_word(bytes: &[u8], value: u8) -> u64 {
    unsafe {
        let rhs = vdupq_n_u8(value);
        let ptr = bytes.as_ptr();
        let mut out = 0u64;
        for chunk in 0..4 {
            let v = vld1q_u8(ptr.add(chunk * 16));
            let m = pack_u8x16(vceqq_u8(v, rhs)) as u64;
            out |= m << (chunk * 16);
        }
        out
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn cmp_u8_word(bytes: &[u8], value: u8, op: CmpOp) -> u64 {
    unsafe {
        let rhs = vdupq_n_u8(value);
        let ptr = bytes.as_ptr();
        let mut out = 0u64;
        for chunk in 0..4 {
            let v = vld1q_u8(ptr.add(chunk * 16));
            let m = pack_u8x16(cmp_u8_vec_neon(v, rhs, op)) as u64;
            out |= m << (chunk * 16);
        }
        out
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn range_u8_word(bytes: &[u8], lo: u8, hi: u8) -> u64 {
    unsafe {
        let lo_v = vdupq_n_u8(lo);
        let span_v = vdupq_n_u8(hi.wrapping_sub(lo));
        let ptr = bytes.as_ptr();
        let mut out = 0u64;
        for chunk in 0..4 {
            let v = vld1q_u8(ptr.add(chunk * 16));
            let sub = vsubq_u8(v, lo_v);
            let m = pack_u8x16(vcleq_u8(sub, span_v)) as u64;
            out |= m << (chunk * 16);
        }
        out
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn in_u8_word(bytes: &[u8], values: &[u8]) -> u64 {
    unsafe {
        let ptr = bytes.as_ptr();
        let mut out = 0u64;
        for chunk in 0..4 {
            let v = vld1q_u8(ptr.add(chunk * 16));
            let mut acc = vdupq_n_u8(0);
            for &value in values {
                acc = vorrq_u8(acc, vceqq_u8(v, vdupq_n_u8(value)));
            }
            let m = pack_u8x16(acc) as u64;
            out |= m << (chunk * 16);
        }
        out
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn eq_u16_word(bytes: &[u8], value: u16) -> u64 {
    unsafe {
        let rhs = vdupq_n_u16(value);
        let ptr = bytes.as_ptr() as *const u16;
        let mut out = 0u64;
        for chunk in 0..8 {
            let v = vld1q_u16(ptr.add(chunk * 8));
            let m = pack_u16x8(vceqq_u16(v, rhs)) as u64;
            out |= m << (chunk * 8);
        }
        out
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn cmp_u16_word(bytes: &[u8], value: u16, op: CmpOp) -> u64 {
    unsafe {
        let rhs = vdupq_n_u16(value);
        let ptr = bytes.as_ptr() as *const u16;
        let mut out = 0u64;
        for chunk in 0..8 {
            let v = vld1q_u16(ptr.add(chunk * 8));
            let m = pack_u16x8(cmp_u16_vec_neon(v, rhs, op)) as u64;
            out |= m << (chunk * 8);
        }
        out
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn range_u16_word(bytes: &[u8], lo: u16, hi: u16) -> u64 {
    unsafe {
        let lo_v = vdupq_n_u16(lo);
        let span_v = vdupq_n_u16(hi.wrapping_sub(lo));
        let ptr = bytes.as_ptr() as *const u16;
        let mut out = 0u64;
        for chunk in 0..8 {
            let v = vld1q_u16(ptr.add(chunk * 8));
            let sub = vsubq_u16(v, lo_v);
            let m = pack_u16x8(vcleq_u16(sub, span_v)) as u64;
            out |= m << (chunk * 8);
        }
        out
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn in_u16_word(bytes: &[u8], values: &[u16]) -> u64 {
    unsafe {
        let ptr = bytes.as_ptr() as *const u16;
        let mut out = 0u64;
        for chunk in 0..8 {
            let v = vld1q_u16(ptr.add(chunk * 8));
            let mut acc = vdupq_n_u16(0);
            for &value in values {
                acc = vorrq_u16(acc, vceqq_u16(v, vdupq_n_u16(value)));
            }
            let m = pack_u16x8(acc) as u64;
            out |= m << (chunk * 8);
        }
        out
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn eq_u32_word(bytes: &[u8], value: u32) -> u64 {
    unsafe {
        let rhs = vdupq_n_u32(value);
        let ptr = bytes.as_ptr() as *const u32;
        let mut out = 0u64;
        for chunk in 0..16 {
            let v = vld1q_u32(ptr.add(chunk * 4));
            let m = pack_u32x4(vceqq_u32(v, rhs)) as u64;
            out |= m << (chunk * 4);
        }
        out
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn cmp_u32_word(bytes: &[u8], value: u32, op: CmpOp) -> u64 {
    unsafe {
        let rhs = vdupq_n_u32(value);
        let ptr = bytes.as_ptr() as *const u32;
        let mut out = 0u64;
        for chunk in 0..16 {
            let v = vld1q_u32(ptr.add(chunk * 4));
            let m = pack_u32x4(cmp_u32_vec_neon(v, rhs, op)) as u64;
            out |= m << (chunk * 4);
        }
        out
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn range_u32_word(bytes: &[u8], lo: u32, hi: u32) -> u64 {
    unsafe {
        let lo_v = vdupq_n_u32(lo);
        let span_v = vdupq_n_u32(hi.wrapping_sub(lo));
        let ptr = bytes.as_ptr() as *const u32;
        let mut out = 0u64;
        for chunk in 0..16 {
            let v = vld1q_u32(ptr.add(chunk * 4));
            let sub = vsubq_u32(v, lo_v);
            let m = pack_u32x4(vcleq_u32(sub, span_v)) as u64;
            out |= m << (chunk * 4);
        }
        out
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn in_u32_word(bytes: &[u8], values: &[u32]) -> u64 {
    unsafe {
        let ptr = bytes.as_ptr() as *const u32;
        let mut out = 0u64;
        for chunk in 0..16 {
            let v = vld1q_u32(ptr.add(chunk * 4));
            let mut acc = vdupq_n_u32(0);
            for &value in values {
                acc = vorrq_u32(acc, vceqq_u32(v, vdupq_n_u32(value)));
            }
            let m = pack_u32x4(acc) as u64;
            out |= m << (chunk * 4);
        }
        out
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn eq_i64_word(bytes: &[u8], value: i64) -> u64 {
    unsafe {
        let rhs = vdupq_n_s64(value);
        let ptr = bytes.as_ptr() as *const i64;
        let mut out = 0u64;
        for chunk in 0..32 {
            let v = vld1q_s64(ptr.add(chunk * 2));
            let m = pack_u64x2(vceqq_s64(v, rhs));
            out |= m << (chunk * 2);
        }
        out
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn cmp_i64_word(bytes: &[u8], value: i64, op: CmpOp) -> u64 {
    unsafe {
        let rhs = vdupq_n_s64(value);
        let ptr = bytes.as_ptr() as *const i64;
        let mut out = 0u64;
        for chunk in 0..32 {
            let v = vld1q_s64(ptr.add(chunk * 2));
            let m = pack_u64x2(cmp_i64_vec_neon(v, rhs, op));
            out |= m << (chunk * 2);
        }
        out
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn in_i64_word(bytes: &[u8], values: &[i64]) -> u64 {
    unsafe {
        let ptr = bytes.as_ptr() as *const i64;
        let mut out = 0u64;
        for chunk in 0..32 {
            let v = vld1q_s64(ptr.add(chunk * 2));
            let mut acc = vdupq_n_u64(0);
            for &value in values {
                acc = vorrq_u64(acc, vceqq_s64(v, vdupq_n_s64(value)));
            }
            let m = pack_u64x2(acc);
            out |= m << (chunk * 2);
        }
        out
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn eq_u64_word(bytes: &[u8], value: u64) -> u64 {
    unsafe {
        let rhs = vdupq_n_u64(value);
        let ptr = bytes.as_ptr() as *const u64;
        let mut out = 0u64;
        for chunk in 0..32 {
            let v = vld1q_u64(ptr.add(chunk * 2));
            let m = pack_u64x2(vceqq_u64(v, rhs));
            out |= m << (chunk * 2);
        }
        out
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn cmp_u64_word(bytes: &[u8], value: u64, op: CmpOp) -> u64 {
    unsafe {
        let rhs = vdupq_n_u64(value);
        let ptr = bytes.as_ptr() as *const u64;
        let mut out = 0u64;
        for chunk in 0..32 {
            let v = vld1q_u64(ptr.add(chunk * 2));
            let m = pack_u64x2(cmp_u64_vec_neon(v, rhs, op));
            out |= m << (chunk * 2);
        }
        out
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn in_u64_word(bytes: &[u8], values: &[u64]) -> u64 {
    unsafe {
        let ptr = bytes.as_ptr() as *const u64;
        let mut out = 0u64;
        for chunk in 0..32 {
            let v = vld1q_u64(ptr.add(chunk * 2));
            let mut acc = vdupq_n_u64(0);
            for &value in values {
                acc = vorrq_u64(acc, vceqq_u64(v, vdupq_n_u64(value)));
            }
            let m = pack_u64x2(acc);
            out |= m << (chunk * 2);
        }
        out
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn eq_f64_word(bytes: &[u8], value: f64) -> u64 {
    unsafe {
        let rhs = vdupq_n_f64(value);
        let ptr = bytes.as_ptr() as *const f64;
        let mut out = 0u64;
        for chunk in 0..32 {
            let v = vld1q_f64(ptr.add(chunk * 2));
            let m = pack_u64x2(vceqq_f64(v, rhs));
            out |= m << (chunk * 2);
        }
        out
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn cmp_f64_word(bytes: &[u8], value: f64, op: CmpOp) -> u64 {
    unsafe {
        let rhs = vdupq_n_f64(value);
        let ptr = bytes.as_ptr() as *const f64;
        let mut out = 0u64;
        for chunk in 0..32 {
            let v = vld1q_f64(ptr.add(chunk * 2));
            let m = pack_u64x2(cmp_f64_vec_neon(v, rhs, op));
            out |= m << (chunk * 2);
        }
        out
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn in_f64_word(bytes: &[u8], values: &[f64]) -> u64 {
    unsafe {
        let ptr = bytes.as_ptr() as *const f64;
        let mut out = 0u64;
        for chunk in 0..32 {
            let v = vld1q_f64(ptr.add(chunk * 2));
            let mut acc = vdupq_n_u64(0);
            for &value in values {
                acc = vorrq_u64(acc, vceqq_f64(v, vdupq_n_f64(value)));
            }
            let m = pack_u64x2(acc);
            out |= m << (chunk * 2);
        }
        out
    }
}
