use super::*;
use crate::column::{ColumnBlockBuilder, ColumnBlockView, IntBlockValues, UintBlockValues};
use izzydb_core::schema::{AttributeType, AttributeValue};

fn encode_int_block(values: &[i64; 256]) -> Vec<u8> {
    let mut builder = ColumnBlockBuilder::new(AttributeType::Int);
    for (slot, &value) in values.iter().enumerate() {
        builder
            .set_attr_value(slot as u8, &AttributeValue::Int(value))
            .unwrap();
    }
    builder.encode()
}

fn encode_uint_block(values: &[u64; 256]) -> Vec<u8> {
    let mut builder = ColumnBlockBuilder::new(AttributeType::Uint);
    for (slot, &value) in values.iter().enumerate() {
        builder
            .set_attr_value(slot as u8, &AttributeValue::Uint(value))
            .unwrap();
    }
    builder.encode()
}

#[test]
fn typed_block_views_expose_payloads() {
    // Int FOR encodings (negative base, narrow/wide deltas), const, and full width.
    let cases_u8: [i64; 256] = std::array::from_fn(|i| -50 + (i % 120) as i64);
    let encoded = encode_int_block(&cases_u8);
    let view = ColumnBlockView::parse(&encoded).unwrap();
    match view.int_values().unwrap() {
        IntBlockValues::ForU8 { base, deltas } => {
            assert_eq!(base, -50);
            assert_eq!(deltas.len(), 256);
            for (slot, &expected) in cases_u8.iter().enumerate() {
                assert_eq!(base.wrapping_add(deltas[slot] as i64), expected);
            }
        }
        other => panic!("expected ForU8, got {other:?}"),
    }

    let cases_u16: [i64; 256] = std::array::from_fn(|i| 1000 + i as i64 * 200);
    let encoded = encode_int_block(&cases_u16);
    let view = ColumnBlockView::parse(&encoded).unwrap();
    match view.int_values().unwrap() {
        IntBlockValues::ForU16 { base, deltas } => {
            assert_eq!(base, 1000);
            assert_eq!(deltas.len(), 512);
            for (slot, &expected) in cases_u16.iter().enumerate() {
                let off = slot * 2;
                let delta = u16::from_le_bytes([deltas[off], deltas[off + 1]]);
                assert_eq!(base.wrapping_add(delta as i64), expected);
            }
        }
        other => panic!("expected ForU16, got {other:?}"),
    }

    let cases_u32: [i64; 256] =
        std::array::from_fn(|i| -2_000_000_000 + i as i64 * 10_000_000);
    let encoded = encode_int_block(&cases_u32);
    let view = ColumnBlockView::parse(&encoded).unwrap();
    match view.int_values().unwrap() {
        IntBlockValues::ForU32 { base, deltas } => {
            assert_eq!(base, -2_000_000_000);
            assert_eq!(deltas.len(), 1024);
            for (slot, &expected) in cases_u32.iter().enumerate() {
                let off = slot * 4;
                let delta = u32::from_le_bytes([
                    deltas[off],
                    deltas[off + 1],
                    deltas[off + 2],
                    deltas[off + 3],
                ]);
                assert_eq!(base.wrapping_add(delta as i64), expected);
            }
        }
        other => panic!("expected ForU32, got {other:?}"),
    }

    let const_values = [-123i64; 256];
    let encoded = encode_int_block(&const_values);
    let view = ColumnBlockView::parse(&encoded).unwrap();
    assert!(matches!(
        view.int_values().unwrap(),
        IntBlockValues::Const(-123)
    ));

    let full_values: [i64; 256] = std::array::from_fn(|i| (i as i64 - 128) * 5_000_000_000);
    let encoded = encode_int_block(&full_values);
    let view = ColumnBlockView::parse(&encoded).unwrap();
    match view.int_values().unwrap() {
        IntBlockValues::Full(bytes) => {
            assert_eq!(bytes.len(), 2048);
            for (slot, &expected) in full_values.iter().enumerate() {
                let off = slot * 8;
                let value = i64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
                assert_eq!(value, expected);
            }
        }
        other => panic!("expected Full, got {other:?}"),
    }

    // Uint FOR and full-width views.
    let u8_values: [u64; 256] = std::array::from_fn(|i| 1000 + (i % 10) as u64);
    let encoded = encode_uint_block(&u8_values);
    let view = ColumnBlockView::parse(&encoded).unwrap();
    match view.uint_values().unwrap() {
        UintBlockValues::ForU8 { base, deltas } => {
            assert_eq!(base, 1000);
            assert_eq!(deltas.len(), 256);
        }
        other => panic!("expected Uint ForU8, got {other:?}"),
    }
    let u64_values: [u64; 256] =
        std::array::from_fn(|i| 5_000_000_000_000 + i as u64 * 50_000_000_000);
    let encoded = encode_uint_block(&u64_values);
    let view = ColumnBlockView::parse(&encoded).unwrap();
    match view.uint_values().unwrap() {
        UintBlockValues::Full(bytes) => {
            assert_eq!(bytes.len(), 2048);
        }
        other => panic!("expected Uint Full, got {other:?}"),
    }

    // Bool bitmap and Float payload.
    let mut builder = ColumnBlockBuilder::new(AttributeType::Bool);
    for slot in 0..256u16 {
        builder
            .set_attr_value(slot as u8, &AttributeValue::Bool(slot % 3 == 0))
            .unwrap();
    }
    let encoded = builder.encode();
    let view = ColumnBlockView::parse(&encoded).unwrap();
    let values = view.bool_values_mask().unwrap();
    for slot in 0..256usize {
        let bit = ((values[slot >> 6] >> (slot & 63)) & 1) != 0;
        assert_eq!(bit, slot % 3 == 0);
    }

    let mut builder = ColumnBlockBuilder::new(AttributeType::Float);
    for slot in 0..256u16 {
        let value = (slot as f64 - 128.0) * 0.5;
        builder
            .set_attr_value(slot as u8, &AttributeValue::Float(value))
            .unwrap();
    }
    let encoded = builder.encode();
    let view = ColumnBlockView::parse(&encoded).unwrap();
    let bytes = view.float_bytes().unwrap();
    assert_eq!(bytes.len(), 2048);
    for slot in 0..256usize {
        let off = slot * 8;
        let bits = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
        assert_eq!(f64::from_bits(bits), (slot as f64 - 128.0) * 0.5);
    }
}

fn available_tiers() -> Vec<ColumnSimdTier> {
    let mut tiers = vec![ColumnSimdTier::Scalar];
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            tiers.push(ColumnSimdTier::Avx2);
        }
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            tiers.push(ColumnSimdTier::Avx512);
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if cfg!(target_feature = "neon") || std::arch::is_aarch64_feature_detected!("neon") {
            tiers.push(ColumnSimdTier::Neon);
        }
    }
    tiers
}

fn mask_list() -> Vec<[u64; 4]> {
    let mut masks = vec![
        [0, 0, 0, 0],
        [u64::MAX; 4],
        [1, 1 << 63, 0x8000_0000_0000_0000, 1 << 5],
        [
            0b1011,
            0x8000_0000_0000_0003,
            0x0000_0000_0000_00FF,
            0x0101_0101_0101_0101,
        ],
        [u64::MAX, 0x1234_5678_9ABC_DEF0, 0, 0xF0F0_F0F0_F0F0_F0F0],
        [3, 0, 0, 0],
        [0, 0, 0, 0xF],
    ];
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..12 {
        let mut m = [0u64; 4];
        for word in &mut m {
            let density = match next() % 4 {
                0 => 1,
                1 => 8,
                2 => 32,
                _ => 64,
            };
            let mut w = 0u64;
            for _ in 0..density {
                w |= 1u64 << (next() % 64);
            }
            *word = w;
        }
        masks.push(m);
    }
    masks
}

const OPS: [CmpOp; 4] = [CmpOp::Lt, CmpOp::Lte, CmpOp::Gt, CmpOp::Gte];

fn assert_eq_mask(tier: ColumnSimdTier, got: [u64; 4], want: [u64; 4], mask: [u64; 4], what: &str) {
    assert_eq!(
        got, want,
        "tier={}: {what} mask={mask:?} got={got:?} want={want:?}",
        tier.name()
    );
    for w in 0..4 {
        assert_eq!(got[w] & !mask[w], 0, "tier={}: {what} escaped active mask", tier.name());
    }
}

#[test]
fn simd_u8_matches_scalar() {
    let tiers = available_tiers();
    let bytes: Vec<u8> = (0..256)
        .map(|i| match i % 16 {
            0 => 0,
            1 => 1,
            2 => 127,
            3 => 128,
            4 => 254,
            5 => 255,
            _ => (i * 37 + 11) as u8,
        })
        .collect();
    let targets = [0u8, 1, 2, 126, 127, 128, 129, 253, 254, 255];
    let ranges = [
        (0, 0),
        (0, 127),
        (1, 128),
        (100, 200),
        (128, 255),
        (255, 255),
        (200, 100),
    ];
    let in_sets: [&[u8]; 5] = [
        &[],
        &[0],
        &[1, 127, 128, 255],
        &[3, 7, 11, 19, 42, 77, 128, 200],
        &[0, 0, 255, 255],
    ];
    for &tier in &tiers {
        for &mask in &mask_list() {
            for &v in &targets {
                let want = eq_u8(ColumnSimdTier::Scalar, &bytes, mask, v);
                assert_eq_mask(tier, eq_u8(tier, &bytes, mask, v), want, mask, "eq_u8");
                for op in OPS {
                    let want = cmp_u8(ColumnSimdTier::Scalar, &bytes, mask, op, v);
                    assert_eq_mask(
                        tier,
                        cmp_u8(tier, &bytes, mask, op, v),
                        want,
                        mask,
                        "cmp_u8",
                    );
                }
            }
            for &(lo, hi) in &ranges {
                let want = range_u8(ColumnSimdTier::Scalar, &bytes, mask, lo, hi);
                assert_eq_mask(
                    tier,
                    range_u8(tier, &bytes, mask, lo, hi),
                    want,
                    mask,
                    "range_u8",
                );
            }
            for vals in in_sets {
                let want = in_u8(ColumnSimdTier::Scalar, &bytes, mask, vals);
                assert_eq_mask(tier, in_u8(tier, &bytes, mask, vals), want, mask, "in_u8");
            }
        }
    }
}

#[test]
fn simd_u16_matches_scalar() {
    let tiers = available_tiers();
    let values: Vec<u16> = (0..256)
        .map(|i| match i % 20 {
            0 => 0,
            1 => 1,
            2 => 127,
            3 => 128,
            4 => 255,
            5 => 256,
            6 => 32767,
            7 => 32768,
            8 => 65534,
            9 => 65535,
            _ => (i * 257 + 13) as u16,
        })
        .collect();
    let mut bytes = Vec::with_capacity(512);
    for v in &values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let targets = [
        0u16,
        1,
        127,
        128,
        255,
        256,
        1000,
        32767,
        32768,
        65534,
        65535,
    ];
    let ranges = [
        (0u16, 0u16),
        (0, 255),
        (128, 32768),
        (256, 65535),
        (65535, 65535),
        (65535, 0),
    ];
    let in_sets: [&[u16]; 4] = [
        &[],
        &[0],
        &[1, 128, 32768, 65535],
        &[3, 7, 255, 256, 1000, 2000, 32767, 65534],
    ];
    for &tier in &tiers {
        for &mask in &mask_list() {
            for &v in &targets {
                let want = eq_u16(ColumnSimdTier::Scalar, &bytes, mask, v);
                assert_eq_mask(tier, eq_u16(tier, &bytes, mask, v), want, mask, "eq_u16");
                for op in OPS {
                    let want = cmp_u16(ColumnSimdTier::Scalar, &bytes, mask, op, v);
                    assert_eq_mask(
                        tier,
                        cmp_u16(tier, &bytes, mask, op, v),
                        want,
                        mask,
                        "cmp_u16",
                    );
                }
            }
            for &(lo, hi) in &ranges {
                let want = range_u16(ColumnSimdTier::Scalar, &bytes, mask, lo, hi);
                assert_eq_mask(
                    tier,
                    range_u16(tier, &bytes, mask, lo, hi),
                    want,
                    mask,
                    "range_u16",
                );
            }
            for vals in in_sets {
                let want = in_u16(ColumnSimdTier::Scalar, &bytes, mask, vals);
                assert_eq_mask(tier, in_u16(tier, &bytes, mask, vals), want, mask, "in_u16");
            }
        }
    }
}

#[test]
fn simd_u32_matches_scalar() {
    let tiers = available_tiers();
    let values: Vec<u32> = (0..256)
        .map(|i| match i % 16 {
            0 => 0,
            1 => 1,
            2 => 255,
            3 => 256,
            4 => 65535,
            5 => 65536,
            6 => 0x8000_0000,
            7 => u32::MAX - 1,
            8 => u32::MAX,
            _ => (i as u32).wrapping_mul(0x9E37_79B9),
        })
        .collect();
    let mut bytes = Vec::with_capacity(1024);
    for v in &values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let targets = [
        0u32,
        1,
        255,
        256,
        65535,
        65536,
        0x7FFF_FFFF,
        0x8000_0000,
        u32::MAX - 1,
        u32::MAX,
    ];
    let ranges = [
        (0u32, 0u32),
        (0, 65535),
        (256, 0x8000_0000),
        (65536, u32::MAX),
        (u32::MAX, u32::MAX),
        (u32::MAX, 0),
    ];
    let in_sets: [&[u32]; 5] = [
        &[],
        &[0],
        &[0, 255, 65536, u32::MAX],
        &[1, 2, 3, 4, 5, 6, 7, 8],
        &[0x8000_0000, 0x8000_0000, u32::MAX],
    ];
    for &tier in &tiers {
        for &mask in &mask_list() {
            for &v in &targets {
                let want = eq_u32(ColumnSimdTier::Scalar, &bytes, mask, v);
                assert_eq_mask(tier, eq_u32(tier, &bytes, mask, v), want, mask, "eq_u32");
                for op in OPS {
                    let want = cmp_u32(ColumnSimdTier::Scalar, &bytes, mask, op, v);
                    assert_eq_mask(
                        tier,
                        cmp_u32(tier, &bytes, mask, op, v),
                        want,
                        mask,
                        "cmp_u32",
                    );
                }
            }
            for &(lo, hi) in &ranges {
                let want = range_u32(ColumnSimdTier::Scalar, &bytes, mask, lo, hi);
                assert_eq_mask(
                    tier,
                    range_u32(tier, &bytes, mask, lo, hi),
                    want,
                    mask,
                    "range_u32",
                );
            }
            for vals in in_sets {
                let want = in_u32(ColumnSimdTier::Scalar, &bytes, mask, vals);
                assert_eq_mask(tier, in_u32(tier, &bytes, mask, vals), want, mask, "in_u32");
            }
        }
    }
}

#[test]
fn simd_i64_matches_scalar() {
    let tiers = available_tiers();
    let values: Vec<i64> = (0..256)
        .map(|i| match i % 16 {
            0 => i64::MIN,
            1 => i64::MIN + 1,
            2 => -1_000_000_000_000,
            3 => -1,
            4 => 0,
            5 => 1,
            6 => 1_000_000_000_000,
            7 => i64::MAX - 1,
            8 => i64::MAX,
            _ => (i as i64).wrapping_mul(0x1E37_79B9_7F4A_7C15),
        })
        .collect();
    let mut bytes = Vec::with_capacity(2048);
    for v in &values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let targets = [
        i64::MIN,
        i64::MIN + 1,
        -1_000_000_000_000,
        -1,
        0,
        1,
        1_000_000_000_000,
        i64::MAX - 1,
        i64::MAX,
    ];
    let in_sets: [&[i64]; 5] = [
        &[],
        &[0],
        &[i64::MIN, -1, 0, i64::MAX],
        &[1, 2, 3, 4],
        &[0, 0, i64::MAX],
    ];
    for &tier in &tiers {
        for &mask in &mask_list() {
            for &v in &targets {
                let want = eq_i64(ColumnSimdTier::Scalar, &bytes, mask, v);
                assert_eq_mask(tier, eq_i64(tier, &bytes, mask, v), want, mask, "eq_i64");
                for op in OPS {
                    let want = cmp_i64(ColumnSimdTier::Scalar, &bytes, mask, op, v);
                    assert_eq_mask(
                        tier,
                        cmp_i64(tier, &bytes, mask, op, v),
                        want,
                        mask,
                        "cmp_i64",
                    );
                }
            }
            for vals in in_sets {
                let want = in_i64(ColumnSimdTier::Scalar, &bytes, mask, vals);
                assert_eq_mask(tier, in_i64(tier, &bytes, mask, vals), want, mask, "in_i64");
            }
        }
    }
}

#[test]
fn simd_u64_matches_scalar() {
    let tiers = available_tiers();
    let values: Vec<u64> = (0..256)
        .map(|i| match i % 16 {
            0 => 0,
            1 => 1,
            2 => i64::MAX as u64,
            3 => i64::MAX as u64 + 1,
            4 => u64::MAX - 1,
            5 => u64::MAX,
            _ => (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        })
        .collect();
    let mut bytes = Vec::with_capacity(2048);
    for v in &values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let targets = [
        0u64,
        1,
        1_000_000_000_000,
        i64::MAX as u64,
        i64::MAX as u64 + 1,
        u64::MAX - 1,
        u64::MAX,
    ];
    let in_sets: [&[u64]; 5] = [
        &[],
        &[0],
        &[0, i64::MAX as u64, u64::MAX],
        &[1, 2, 3, 4],
        &[u64::MAX, u64::MAX, 1],
    ];
    for &tier in &tiers {
        for &mask in &mask_list() {
            for &v in &targets {
                let want = eq_u64(ColumnSimdTier::Scalar, &bytes, mask, v);
                assert_eq_mask(tier, eq_u64(tier, &bytes, mask, v), want, mask, "eq_u64");
                for op in OPS {
                    let want = cmp_u64(ColumnSimdTier::Scalar, &bytes, mask, op, v);
                    assert_eq_mask(
                        tier,
                        cmp_u64(tier, &bytes, mask, op, v),
                        want,
                        mask,
                        "cmp_u64",
                    );
                }
            }
            for vals in in_sets {
                let want = in_u64(ColumnSimdTier::Scalar, &bytes, mask, vals);
                assert_eq_mask(tier, in_u64(tier, &bytes, mask, vals), want, mask, "in_u64");
            }
        }
    }
}

#[test]
fn simd_f64_matches_scalar() {
    let tiers = available_tiers();
    let special = [
        f64::NEG_INFINITY,
        -1e300,
        -1.0,
        -0.0,
        0.0,
        1.0,
        1e300,
        f64::INFINITY,
        f64::NAN,
    ];
    let values: Vec<f64> = (0..256)
        .map(|i| {
            if i < special.len() {
                special[i]
            } else {
                (i as f64 - 128.5) * 0.25
            }
        })
        .collect();
    let mut bytes = Vec::with_capacity(2048);
    for v in &values {
        bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    let targets = [
        f64::NEG_INFINITY,
        -1e300,
        -1.0,
        -0.0,
        0.0,
        1.0,
        2.25,
        1e300,
        f64::INFINITY,
        f64::NAN,
    ];
    let in_sets: [&[f64]; 5] = [
        &[],
        &[0.0],
        &[-0.0, 1.0, f64::NAN],
        &[1.0, 2.25, 1e300, -1e300, f64::NAN],
        &[f64::NAN],
    ];
    for &tier in &tiers {
        for &mask in &mask_list() {
            for &v in &targets {
                let want = eq_f64(ColumnSimdTier::Scalar, &bytes, mask, v);
                assert_eq_mask(tier, eq_f64(tier, &bytes, mask, v), want, mask, "eq_f64");
                for op in OPS {
                    let want = cmp_f64(ColumnSimdTier::Scalar, &bytes, mask, op, v);
                    assert_eq_mask(
                        tier,
                        cmp_f64(tier, &bytes, mask, op, v),
                        want,
                        mask,
                        "cmp_f64",
                    );
                }
            }
            for vals in in_sets {
                let want = in_f64(ColumnSimdTier::Scalar, &bytes, mask, vals);
                assert_eq_mask(tier, in_f64(tier, &bytes, mask, vals), want, mask, "in_f64");
            }
        }
    }
}
