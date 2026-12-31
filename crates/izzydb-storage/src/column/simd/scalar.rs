//! Portable scalar reference kernels and sparse-word helpers for column filter evaluation.
//!
//! These helpers evaluate only the active bits of one 64-slot mask word directly against a
//! hoisted typed payload slice (no per-slot block header, type, or FOR dispatch). They serve
//! both as the scalar fallback tier and as the sparse-word path for SIMD tiers.

use crate::CmpOp;

/// Iterate the set bits of `active`, calling `matches` with each slot index.
#[inline(always)]
pub(super) fn for_each_active_slot(active: u64, mut f: impl FnMut(usize)) {
    let mut bits = active;
    while bits != 0 {
        let bit = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        f(bit);
    }
}

#[inline]
pub(super) fn sparse_u8_word(
    bytes: &[u8],
    active: u64,
    mut matches: impl FnMut(u8) -> bool,
) -> u64 {
    let mut out = 0u64;
    for_each_active_slot(active, |bit| {
        if matches(bytes[bit]) {
            out |= 1u64 << bit;
        }
    });
    out
}

#[inline]
pub(super) fn sparse_u16_word(
    bytes: &[u8],
    active: u64,
    mut matches: impl FnMut(u16) -> bool,
) -> u64 {
    let mut out = 0u64;
    for_each_active_slot(active, |bit| {
        let off = bit * 2;
        let value = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
        if matches(value) {
            out |= 1u64 << bit;
        }
    });
    out
}

#[inline]
pub(super) fn sparse_u32_word(
    bytes: &[u8],
    active: u64,
    mut matches: impl FnMut(u32) -> bool,
) -> u64 {
    let mut out = 0u64;
    for_each_active_slot(active, |bit| {
        let off = bit * 4;
        let value = u32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]);
        if matches(value) {
            out |= 1u64 << bit;
        }
    });
    out
}

#[inline]
pub(super) fn sparse_i64_word(
    bytes: &[u8],
    active: u64,
    mut matches: impl FnMut(i64) -> bool,
) -> u64 {
    let mut out = 0u64;
    for_each_active_slot(active, |bit| {
        let off = bit * 8;
        let value = i64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
        if matches(value) {
            out |= 1u64 << bit;
        }
    });
    out
}

#[inline]
pub(super) fn sparse_u64_word(
    bytes: &[u8],
    active: u64,
    mut matches: impl FnMut(u64) -> bool,
) -> u64 {
    let mut out = 0u64;
    for_each_active_slot(active, |bit| {
        let off = bit * 8;
        let value = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
        if matches(value) {
            out |= 1u64 << bit;
        }
    });
    out
}

#[inline]
pub(super) fn sparse_f64_word(
    bytes: &[u8],
    active: u64,
    mut matches: impl FnMut(f64) -> bool,
) -> u64 {
    let mut out = 0u64;
    for_each_active_slot(active, |bit| {
        let off = bit * 8;
        let bits = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
        if matches(f64::from_bits(bits)) {
            out |= 1u64 << bit;
        }
    });
    out
}

#[inline]
pub(super) fn dense_u8_word(bytes: &[u8], matches: impl Fn(u8) -> bool) -> u64 {
    let mut out = 0u64;
    for (bit, &value) in bytes.iter().enumerate() {
        if matches(value) {
            out |= 1u64 << bit;
        }
    }
    out
}

#[inline]
pub(super) fn dense_u16_word(bytes: &[u8], matches: impl Fn(u16) -> bool) -> u64 {
    let mut out = 0u64;
    for bit in 0..64 {
        let off = bit * 2;
        let value = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
        if matches(value) {
            out |= 1u64 << bit;
        }
    }
    out
}

#[inline]
pub(super) fn dense_u32_word(bytes: &[u8], matches: impl Fn(u32) -> bool) -> u64 {
    let mut out = 0u64;
    for bit in 0..64 {
        let off = bit * 4;
        let value = u32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]);
        if matches(value) {
            out |= 1u64 << bit;
        }
    }
    out
}

#[inline]
pub(super) fn dense_i64_word(bytes: &[u8], matches: impl Fn(i64) -> bool) -> u64 {
    let mut out = 0u64;
    for bit in 0..64 {
        let off = bit * 8;
        let value = i64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
        if matches(value) {
            out |= 1u64 << bit;
        }
    }
    out
}

#[inline]
pub(super) fn dense_u64_word(bytes: &[u8], matches: impl Fn(u64) -> bool) -> u64 {
    let mut out = 0u64;
    for bit in 0..64 {
        let off = bit * 8;
        let value = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
        if matches(value) {
            out |= 1u64 << bit;
        }
    }
    out
}

#[inline]
pub(super) fn dense_f64_word(bytes: &[u8], matches: impl Fn(f64) -> bool) -> u64 {
    let mut out = 0u64;
    for bit in 0..64 {
        let off = bit * 8;
        let bits = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
        if matches(f64::from_bits(bits)) {
            out |= 1u64 << bit;
        }
    }
    out
}

#[inline]
pub(super) fn cmp_ord_matches(ord: std::cmp::Ordering, op: CmpOp) -> bool {
    match op {
        CmpOp::Lt => ord == std::cmp::Ordering::Less,
        CmpOp::Lte => ord != std::cmp::Ordering::Greater,
        CmpOp::Gt => ord == std::cmp::Ordering::Greater,
        CmpOp::Gte => ord != std::cmp::Ordering::Less,
    }
}
