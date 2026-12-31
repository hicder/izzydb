//! Column-filter SIMD microbenchmark and warm-cache `ColumnFilter::match_candidates` benchmark.
//!
//! ```bash
//! cargo run --release -p izzydb-bench --bin column_filter_bench -- --iters 5000 --rows 262144
//! ```
//!
//! Layer 1 times the runtime-dispatched `izzydb-storage` column kernels against the scalar
//! reference on in-memory 256-slot blocks for every physical encoding and a per-word candidate
//! density sweep (`1..=64` active bits per 64-slot word), asserting bit-exact mask equivalence.
//!
//! Layer 2 builds a sealed 1,024-block collection and times the warm-cache columnar candidate
//! matcher across representative `search/filtered.rs` batch sizes (64/256/512 sorted `RowId`s),
//! sparse/medium/dense candidate clustering, and single/multi-attribute predicates, verifying
//! every result against a brute-force `Filter::matches` oracle.

use std::time::Instant;

use izzydb::{
    AttributeConfig, AttributeType, AttributeValue, Attributes, Collection, CollectionConfig,
    Document, Filter, RowId,
};
use izzydb_storage::column::simd::{
    ColumnSimdTier, cmp_f64, cmp_i64, cmp_u16, cmp_u32, cmp_u64, cmp_u8, eq_f64, eq_i64,
    eq_u16, eq_u32, eq_u64, eq_u8, in_f64, in_i64, in_u16, in_u32, in_u8, range_u16,
    range_u32, range_u8,
};
use izzydb_storage::column::{
    CmpOp, ColumnBlockBuilder, ColumnBlockView, DictBlockCodes, IntBlockValues, UintBlockValues,
};

fn arg_usize(args: &[String], name: &str, default: usize) -> usize {
    args.windows(2)
        .find(|w| w[0] == name)
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(default)
}

fn encode_block(
    attr_type: AttributeType,
    values: impl IntoIterator<Item = (u8, AttributeValue)>,
) -> Vec<u8> {
    let mut builder = ColumnBlockBuilder::new(attr_type);
    for (slot, value) in values {
        builder.set_attr_value(slot, &value).unwrap();
    }
    builder.encode()
}

fn encode_int_values(values: &[i64; 256]) -> Vec<u8> {
    encode_block(
        AttributeType::Int,
        values
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u8, AttributeValue::Int(v))),
    )
}

fn encode_uint_values(values: &[u64; 256]) -> Vec<u8> {
    encode_block(
        AttributeType::Uint,
        values
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u8, AttributeValue::Uint(v))),
    )
}

fn encode_float_values(values: &[f64; 256]) -> Vec<u8> {
    encode_block(
        AttributeType::Float,
        values
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u8, AttributeValue::Float(v))),
    )
}

fn extract_int_for_u8(values: &[i64; 256]) -> (i64, Vec<u8>) {
    let encoded = encode_int_values(values);
    let view = ColumnBlockView::parse(&encoded).unwrap();
    match view.int_values().unwrap() {
        IntBlockValues::ForU8 { base, deltas } => (base, deltas.to_vec()),
        other => panic!("expected ForU8 block, got {other:?}"),
    }
}

fn extract_int_for_u16(values: &[i64; 256]) -> (i64, Vec<u8>) {
    let encoded = encode_int_values(values);
    let view = ColumnBlockView::parse(&encoded).unwrap();
    match view.int_values().unwrap() {
        IntBlockValues::ForU16 { base, deltas } => (base, deltas.to_vec()),
        other => panic!("expected ForU16 block, got {other:?}"),
    }
}

fn extract_int_for_u32(values: &[i64; 256]) -> (i64, Vec<u8>) {
    let encoded = encode_int_values(values);
    let view = ColumnBlockView::parse(&encoded).unwrap();
    match view.int_values().unwrap() {
        IntBlockValues::ForU32 { base, deltas } => (base, deltas.to_vec()),
        other => panic!("expected ForU32 block, got {other:?}"),
    }
}

fn extract_int_full(values: &[i64; 256]) -> Vec<u8> {
    let encoded = encode_int_values(values);
    let view = ColumnBlockView::parse(&encoded).unwrap();
    match view.int_values().unwrap() {
        IntBlockValues::Full(bytes) => bytes.to_vec(),
        other => panic!("expected Full Int block, got {other:?}"),
    }
}

fn extract_uint_for_u8(values: &[u64; 256]) -> (u64, Vec<u8>) {
    let encoded = encode_uint_values(values);
    let view = ColumnBlockView::parse(&encoded).unwrap();
    match view.uint_values().unwrap() {
        UintBlockValues::ForU8 { base, deltas } => (base, deltas.to_vec()),
        other => panic!("expected ForU8 Uint block, got {other:?}"),
    }
}

fn extract_uint_full(values: &[u64; 256]) -> Vec<u8> {
    let encoded = encode_uint_values(values);
    let view = ColumnBlockView::parse(&encoded).unwrap();
    match view.uint_values().unwrap() {
        UintBlockValues::Full(bytes) => bytes.to_vec(),
        other => panic!("expected Full Uint block, got {other:?}"),
    }
}

fn encode_dict_payload(width: u8, codes: &[u32; 256]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(8 + 256 * width as usize);
    bytes.push(1); // version
    bytes.push(AttributeType::String.as_u8());
    bytes.push(width);
    bytes.push(0x01 | 0x04); // ALL_PRESENT | DICT
    bytes.extend_from_slice(&256u16.to_le_bytes());
    bytes.extend_from_slice(&0u16.to_le_bytes());
    for &code in codes {
        match width {
            1 => bytes.push(code as u8),
            2 => bytes.extend_from_slice(&(code as u16).to_le_bytes()),
            4 => bytes.extend_from_slice(&code.to_le_bytes()),
            _ => unreachable!(),
        }
    }
    bytes
}

fn extract_dict_payload(width: u8, codes: &[u32; 256]) -> Vec<u8> {
    let encoded = encode_dict_payload(width, codes);
    let view = ColumnBlockView::parse(&encoded).unwrap();
    match view.dict_codes().unwrap() {
        DictBlockCodes::U8(bytes) => bytes.to_vec(),
        DictBlockCodes::U16(bytes) => bytes.to_vec(),
        DictBlockCodes::U32(bytes) => bytes.to_vec(),
        other => panic!("expected dict width {width} block, got {other:?}"),
    }
}

#[derive(Debug, Clone)]
enum L1Op {
    BoolEq(bool),
    BoolNotEq(bool),
    U8Eq(u8),
    U8Cmp(CmpOp, u8),
    U8Range(u8, u8),
    U8In(Vec<u8>),
    U16Eq(u16),
    U16Cmp(CmpOp, u16),
    U16Range(u16, u16),
    U16In(Vec<u16>),
    U32Eq(u32),
    U32Cmp(CmpOp, u32),
    U32Range(u32, u32),
    U32In(Vec<u32>),
    I64Eq(i64),
    I64Cmp(CmpOp, i64),
    I64In(Vec<i64>),
    U64Eq(u64),
    U64Cmp(CmpOp, u64),
    F64Eq(f64),
    F64Cmp(CmpOp, f64),
    F64In(Vec<f64>),
}

struct L1Case {
    name: String,
    payload: Vec<u8>,
    op: L1Op,
}

impl L1Case {
    fn payload_bytes(&self) -> usize {
        self.payload.len()
    }
}

fn build_l1_cases() -> Vec<L1Case> {
    let mut cases = Vec::new();
    let mut push = |name: &str, payload: Vec<u8>, op: L1Op| {
        cases.push(L1Case {
            name: name.to_string(),
            payload,
            op,
        });
    };

    // Bool
    let encoded = encode_block(
        AttributeType::Bool,
        (0..256).map(|i| (i as u8, AttributeValue::Bool(i % 3 == 0))),
    );
    let view = ColumnBlockView::parse(&encoded).unwrap();
    let values = view.bool_values_mask().unwrap();
    let mut bool_payload = Vec::with_capacity(32);
    for w in values {
        bool_payload.extend_from_slice(&w.to_le_bytes());
    }
    push("bool eq true", bool_payload.clone(), L1Op::BoolEq(true));
    push("bool neq false", bool_payload, L1Op::BoolNotEq(false));

    // Int FOR u8
    let values: [i64; 256] = std::array::from_fn(|i| -50 + (i % 120) as i64);
    let (base, deltas) = extract_int_for_u8(&values);
    push("int for_u8 eq", deltas.clone(), L1Op::U8Eq((5 - base) as u8));
    push("int for_u8 lt", deltas.clone(), L1Op::U8Cmp(CmpOp::Lt, (0 - base) as u8));
    push(
        "int for_u8 in4",
        deltas,
        L1Op::U8In(vec![
            (-40 - base) as u8,
            (-10 - base) as u8,
            (0 - base) as u8,
            (40 - base) as u8,
        ]),
    );

    // Int FOR u16
    let values: [i64; 256] =
        std::array::from_fn(|i| 10_000 + ((i * 211) % 40_000) as i64);
    let (base, deltas) = extract_int_for_u16(&values);
    push("int for_u16 eq", deltas.clone(), L1Op::U16Eq((20_000 - base) as u16));
    push(
        "int for_u16 lt",
        deltas.clone(),
        L1Op::U16Cmp(CmpOp::Lt, (30_000 - base) as u16),
    );
    push(
        "int for_u16 in4",
        deltas,
        L1Op::U16In(vec![
            (12_000 - base) as u16,
            (20_000 - base) as u16,
            (35_000 - base) as u16,
            (49_000 - base) as u16,
        ]),
    );

    // Int FOR u32
    let values: [i64; 256] =
        std::array::from_fn(|i| -1_000_000_000 + i as i64 * 5_000_000);
    let (_base, deltas) = extract_int_for_u32(&values);
    push("int for_u32 eq", deltas.clone(), L1Op::U32Eq(1_000_000_000));
    push(
        "int for_u32 lt",
        deltas.clone(),
        L1Op::U32Cmp(CmpOp::Lt, 900_000_000),
    );
    push(
        "int for_u32 in4",
        deltas,
        L1Op::U32In(vec![100_000_000, 500_000_000, 1_000_000_000, 1_250_000_000]),
    );

    // Int full width i64
    let values: [i64; 256] =
        std::array::from_fn(|i| -5_000_000_000_000 + i as i64 * 50_000_000_000);
    let payload = extract_int_full(&values);
    push("int full_i64 eq", payload.clone(), L1Op::I64Eq(values[42]));
    push("int full_i64 lt", payload.clone(), L1Op::I64Cmp(CmpOp::Lt, 0));
    push(
        "int full_i64 in4",
        payload,
        L1Op::I64In(vec![values[1], values[50], values[100], values[200]]),
    );

    // Uint FOR u8
    let values: [u64; 256] = std::array::from_fn(|i| 1000 + (i % 10) as u64);
    let (base, deltas) = extract_uint_for_u8(&values);
    push("uint for_u8 eq", deltas.clone(), L1Op::U8Eq((1005 - base) as u8));
    push(
        "uint for_u8 gte",
        deltas,
        L1Op::U8Cmp(CmpOp::Gte, (1003 - base) as u8),
    );

    // Uint full width u64
    let values: [u64; 256] =
        std::array::from_fn(|i| 5_000_000_000_000 + i as u64 * 50_000_000_000);
    let payload = extract_uint_full(&values);
    push("uint full_u64 eq", payload.clone(), L1Op::U64Eq(values[10]));
    push("uint full_u64 gte", payload, L1Op::U64Cmp(CmpOp::Gte, values[128]));

    // Float
    let values: [f64; 256] = std::array::from_fn(|i| (i as f64 - 128.0) * 0.5);
    let encoded = encode_float_values(&values);
    let view = ColumnBlockView::parse(&encoded).unwrap();
    let payload = view.float_bytes().unwrap().to_vec();
    push("float lt", payload.clone(), L1Op::F64Cmp(CmpOp::Lt, 0.0));
    push("float eq", payload.clone(), L1Op::F64Eq(12.5));
    push(
        "float in4",
        payload,
        L1Op::F64In(vec![-40.0, -10.0, 0.0, 30.0]),
    );

    // Dictionary codes: u8 / u16 / u32
    let codes_u8: [u32; 256] = std::array::from_fn(|i| ((i * 7) % 50) as u32);
    let payload = extract_dict_payload(1, &codes_u8);
    push("dict u8 eq", payload.clone(), L1Op::U8Eq(codes_u8[42] as u8));
    push("dict u8 range", payload.clone(), L1Op::U8Range(10, 30));
    push(
        "dict u8 in4",
        payload,
        L1Op::U8In(vec![
            codes_u8[0] as u8,
            codes_u8[50] as u8,
            codes_u8[100] as u8,
            codes_u8[200] as u8,
        ]),
    );

    let codes_u16: [u32; 256] = std::array::from_fn(|i| ((i * 211) % 50_000) as u32);
    let payload = extract_dict_payload(2, &codes_u16);
    push("dict u16 eq", payload.clone(), L1Op::U16Eq(codes_u16[42] as u16));
    push("dict u16 range", payload.clone(), L1Op::U16Range(10_000, 40_000));
    push(
        "dict u16 in4",
        payload,
        L1Op::U16In(vec![
            codes_u16[0] as u16,
            codes_u16[50] as u16,
            codes_u16[100] as u16,
            codes_u16[200] as u16,
        ]),
    );

    let codes_u32: [u32; 256] = std::array::from_fn(|i| {
        70_000 + ((i as u32).wrapping_mul(1_000_003) % 3_900_000_000)
    });
    let payload = extract_dict_payload(4, &codes_u32);
    push("dict u32 eq", payload.clone(), L1Op::U32Eq(codes_u32[42]));
    push(
        "dict u32 range",
        payload.clone(),
        L1Op::U32Range(1_000_000, 3_000_000_000),
    );
    push(
        "dict u32 in4",
        payload,
        L1Op::U32In(vec![codes_u32[0], codes_u32[50], codes_u32[100], codes_u32[200]]),
    );

    cases
}

#[inline]
fn mask_not(mask: [u64; 4], cand: [u64; 4]) -> [u64; 4] {
    [
        !mask[0] & cand[0],
        !mask[1] & cand[1],
        !mask[2] & cand[2],
        !mask[3] & cand[3],
    ]
}

fn bool_eval(tier: ColumnSimdTier, payload: &[u8], cand: [u64; 4], want: bool) -> [u64; 4] {
    let mut values = [0u64; 4];
    for (i, w) in values.iter_mut().enumerate() {
        *w = u64::from_le_bytes(payload[i * 8..i * 8 + 8].try_into().unwrap());
    }
    if tier == ColumnSimdTier::Scalar {
        let mut out = [0u64; 4];
        for w in 0..4 {
            let mut bits = cand[w];
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let value = ((values[w] >> bit) & 1) != 0;
                if value == want {
                    out[w] |= 1u64 << bit;
                }
            }
        }
        out
    } else {
        let mut out = [0u64; 4];
        for w in 0..4 {
            let m = if want { values[w] } else { !values[w] };
            out[w] = m & cand[w];
        }
        out
    }
}

fn eval_l1_case(tier: ColumnSimdTier, case: &L1Case, mask: [u64; 4]) -> [u64; 4] {
    let bytes = case.payload.as_slice();
    match &case.op {
        L1Op::BoolEq(v) => bool_eval(tier, bytes, mask, *v),
        L1Op::BoolNotEq(v) => mask_not(bool_eval(tier, bytes, mask, *v), mask),
        L1Op::U8Eq(v) => eq_u8(tier, bytes, mask, *v),
        L1Op::U8Cmp(op, v) => cmp_u8(tier, bytes, mask, *op, *v),
        L1Op::U8Range(lo, hi) => range_u8(tier, bytes, mask, *lo, *hi),
        L1Op::U8In(vals) => in_u8(tier, bytes, mask, vals),
        L1Op::U16Eq(v) => eq_u16(tier, bytes, mask, *v),
        L1Op::U16Cmp(op, v) => cmp_u16(tier, bytes, mask, *op, *v),
        L1Op::U16Range(lo, hi) => range_u16(tier, bytes, mask, *lo, *hi),
        L1Op::U16In(vals) => in_u16(tier, bytes, mask, vals),
        L1Op::U32Eq(v) => eq_u32(tier, bytes, mask, *v),
        L1Op::U32Cmp(op, v) => cmp_u32(tier, bytes, mask, *op, *v),
        L1Op::U32Range(lo, hi) => range_u32(tier, bytes, mask, *lo, *hi),
        L1Op::U32In(vals) => in_u32(tier, bytes, mask, vals),
        L1Op::I64Eq(v) => eq_i64(tier, bytes, mask, *v),
        L1Op::I64Cmp(op, v) => cmp_i64(tier, bytes, mask, *op, *v),
        L1Op::I64In(vals) => in_i64(tier, bytes, mask, vals),
        L1Op::U64Eq(v) => eq_u64(tier, bytes, mask, *v),
        L1Op::U64Cmp(op, v) => cmp_u64(tier, bytes, mask, *op, *v),
        L1Op::F64Eq(v) => eq_f64(tier, bytes, mask, *v),
        L1Op::F64Cmp(op, v) => cmp_f64(tier, bytes, mask, *op, *v),
        L1Op::F64In(vals) => in_f64(tier, bytes, mask, vals),
    }
}

fn measure_l1(
    tier: ColumnSimdTier,
    case: &L1Case,
    mask: [u64; 4],
    iters: usize,
) -> (f64, [u64; 4]) {
    let mut out = [0u64; 4];
    let start = Instant::now();
    for _ in 0..iters {
        out = std::hint::black_box(eval_l1_case(
            tier,
            std::hint::black_box(case),
            std::hint::black_box(mask),
        ));
    }
    (start.elapsed().as_nanos() as f64 / iters as f64, out)
}

fn time_l1_pair(
    scalar_tier: ColumnSimdTier,
    simd_tier: ColumnSimdTier,
    case: &L1Case,
    mask: [u64; 4],
    iters: usize,
) -> ((f64, [u64; 4]), (f64, [u64; 4])) {
    // Warm up both tiers, then alternate measurement order across rounds so CPU frequency
    // drift and cache state do not systematically bias one tier.
    let _ = eval_l1_case(scalar_tier, case, mask);
    let _ = eval_l1_case(simd_tier, case, mask);
    let mut best_scalar = (f64::INFINITY, [0u64; 4]);
    let mut best_simd = (f64::INFINITY, [0u64; 4]);
    for round in 0..5 {
        let (s, d) = if round % 2 == 0 {
            let s = measure_l1(scalar_tier, case, mask, iters);
            let d = measure_l1(simd_tier, case, mask, iters);
            (s, d)
        } else {
            let d = measure_l1(simd_tier, case, mask, iters);
            let s = measure_l1(scalar_tier, case, mask, iters);
            (s, d)
        };
        if s.0 < best_scalar.0 {
            best_scalar = s;
        }
        if d.0 < best_simd.0 {
            best_simd = d;
        }
    }
    (best_scalar, best_simd)
}

fn run_layer1(iters: usize) {
    let cases = build_l1_cases();
    let scalar = ColumnSimdTier::Scalar;
    let simd = ColumnSimdTier::detect();
    let densities = [1u32, 2, 4, 8, 16, 32, 64];
    println!(
        "Layer 1: in-memory ColumnBlock kernel microbench (iters={iters}, simd_tier={})",
        simd.name()
    );
    println!(
        "{:<22} {:>6} {:>11} {:>11} {:>8} {:>8}",
        "case", "bits/w", "scalar_ns", "simd_ns", "speedup", "GB/s"
    );
    for case in &cases {
        for &bits in &densities {
            let word = if bits == 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            };
            let mask = [word; 4];
            let ref_mask = eval_l1_case(scalar, case, mask);
            let got_mask = eval_l1_case(simd, case, mask);
            assert_eq!(
                got_mask, ref_mask,
                "mask mismatch case={} bits={bits}",
                case.name
            );
            let ((scalar_ns, _), (simd_ns, _)) = time_l1_pair(scalar, simd, case, mask, iters);
            let speedup = scalar_ns / simd_ns.max(f64::EPSILON);
            let gbs = case.payload_bytes() as f64 / simd_ns.max(f64::EPSILON);
            println!(
                "{:<22} {:>6} {:>11.2} {:>11.2} {:>7.2}x {:>8.2}",
                case.name, bits, scalar_ns, simd_ns, speedup, gbs
            );
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct RowValues {
    bool_attr: Option<bool>,
    for_u8: Option<i64>,
    for_u16: Option<i64>,
    for_u32: Option<i64>,
    full_i64: Option<i64>,
    score: Option<f64>,
    dict_u8: Option<u8>,
    dict_u16: Option<u16>,
}

fn row_attributes(values: &RowValues) -> Attributes {
    let mut attrs = Attributes::new();
    if let Some(v) = values.bool_attr {
        attrs.insert("bool_attr".into(), AttributeValue::Bool(v));
    }
    if let Some(v) = values.for_u8 {
        attrs.insert("for_u8".into(), AttributeValue::Int(v));
    }
    if let Some(v) = values.for_u16 {
        attrs.insert("for_u16".into(), AttributeValue::Int(v));
    }
    if let Some(v) = values.for_u32 {
        attrs.insert("for_u32".into(), AttributeValue::Int(v));
    }
    if let Some(v) = values.full_i64 {
        attrs.insert("full_i64".into(), AttributeValue::Int(v));
    }
    if let Some(v) = values.score {
        attrs.insert("score".into(), AttributeValue::Float(v));
    }
    if let Some(c) = values.dict_u8 {
        attrs.insert("dict_u8".into(), AttributeValue::String(format!("u{c:02}")));
    }
    if let Some(c) = values.dict_u16 {
        attrs.insert(
            "dict_u16".into(),
            AttributeValue::String(format!("w{c:03}")),
        );
    }
    attrs
}

fn build_collection(rows: usize) -> (tempfile::TempDir, Collection, Vec<RowValues>) {
    let config = CollectionConfig::without_vectors()
        .with_seal_rows(rows as u32 + 1)
        .with_attribute("bool_attr", AttributeType::Bool, true)
        .with_attribute("for_u8", AttributeType::Int, true)
        .with_attribute("for_u16", AttributeType::Int, true)
        .with_attribute("for_u32", AttributeType::Int, true)
        .with_attribute("full_i64", AttributeType::Int, true)
        .with_attribute("score", AttributeType::Float, true)
        .with_attribute_config(
            AttributeConfig::new("dict_u8", AttributeType::String)
                .filterable(true)
                .with_dictionary(true),
        )
        .with_attribute_config(
            AttributeConfig::new("dict_u16", AttributeType::String)
                .filterable(true)
                .with_dictionary(true),
        );
    let dir = tempfile::TempDir::new().unwrap();
    let mut collection = Collection::open(dir.path(), config).unwrap();
    let mut row_values = Vec::with_capacity(rows);
    let mut docs = Vec::with_capacity(8192);
    for i in 0..rows {
        let mut values = RowValues::default();
        let mut attrs = Attributes::new();
        if i % 19 != 0 {
            let v = i % 2 == 0;
            values.bool_attr = Some(v);
            attrs.insert("bool_attr".into(), AttributeValue::Bool(v));
        }
        if i % 10 != 0 {
            let v = (i % 120) as i64 - 50;
            values.for_u8 = Some(v);
            attrs.insert("for_u8".into(), AttributeValue::Int(v));
        }
        if i % 11 != 0 {
            let v = 10_000 + (i % 40_000) as i64;
            values.for_u16 = Some(v);
            attrs.insert("for_u16".into(), AttributeValue::Int(v));
        }
        if i % 12 != 0 {
            let v = -1_000_000_000 + (i % 2_000_000_000) as i64;
            values.for_u32 = Some(v);
            attrs.insert("for_u32".into(), AttributeValue::Int(v));
        }
        if i % 13 != 0 {
            let v = (i as i64) * 1_000_000_000_000 + (i % 97) as i64;
            values.full_i64 = Some(v);
            attrs.insert("full_i64".into(), AttributeValue::Int(v));
        }
        if i % 14 != 0 {
            let v = ((i * 37) % 1000) as f64 / 10.0;
            values.score = Some(v);
            attrs.insert("score".into(), AttributeValue::Float(v));
        }
        if i % 15 != 0 {
            let c = (i % 32) as u8;
            values.dict_u8 = Some(c);
            attrs.insert("dict_u8".into(), AttributeValue::String(format!("u{c:02}")));
        }
        if i % 16 != 0 {
            let c = if i % 256 == 1 {
                299u16
            } else {
                (i % 256) as u16
            };
            values.dict_u16 = Some(c);
            attrs.insert(
                "dict_u16".into(),
                AttributeValue::String(format!("w{c:03}")),
            );
        }
        row_values.push(values);
        docs.push(Document {
            id: i as u64,
            embedding: None,
            attributes: attrs,
        });
        if docs.len() >= 8192 {
            collection.upsert_batch(&docs).unwrap();
            docs.clear();
        }
    }
    if !docs.is_empty() {
        collection.upsert_batch(&docs).unwrap();
    }
    collection.seal().unwrap();
    (dir, collection, row_values)
}

fn layer2_filters() -> Vec<(&'static str, Filter)> {
    vec![
        ("float_lt60", Filter::Lt("score".into(), 60.0.into())),
        ("float_eq50", Filter::Eq("score".into(), 50.0.into())),
        (
            "float_in4",
            Filter::In(
                "score".into(),
                vec![1.0.into(), 2.5.into(), 50.0.into(), 99.9.into()],
            ),
        ),
        ("bool_eq_true", Filter::Eq("bool_attr".into(), true.into())),
        ("bool_neq_true", Filter::NotEq("bool_attr".into(), true.into())),
        (
            "bool_in2",
            Filter::In("bool_attr".into(), vec![true.into(), false.into()]),
        ),
        ("for_u8_lt", Filter::Lt("for_u8".into(), 1i64.into())),
        ("for_u8_eq", Filter::Eq("for_u8".into(), 5i64.into())),
        (
            "for_u8_in4",
            Filter::In(
                "for_u8".into(),
                vec![(-50i64).into(), (-10i64).into(), 0i64.into(), 50i64.into()],
            ),
        ),
        (
            "for_u8_eq_oor",
            Filter::Eq("for_u8".into(), 10_000i64.into()),
        ),
        ("for_u16_gte", Filter::Gte("for_u16".into(), 30_000i64.into())),
        ("for_u16_eq", Filter::Eq("for_u16".into(), 20_000i64.into())),
        ("for_u32_lt", Filter::Lt("for_u32".into(), 0i64.into())),
        ("for_u32_eq", Filter::Eq("for_u32".into(), 0i64.into())),
        (
            "full_i64_lt",
            Filter::Lt("full_i64".into(), 100_000_000_000_000_000i64.into()),
        ),
        (
            "full_i64_in4",
            Filter::In(
                "full_i64".into(),
                vec![
                    (1_000_000_000_000i64).into(),
                    (10_000_000_000_000i64).into(),
                    (50_000_000_000_000i64).into(),
                    (100_000_000_000_000i64).into(),
                ],
            ),
        ),
        ("dict_u8_eq", Filter::Eq("dict_u8".into(), "u07".into())),
        ("dict_u8_gt", Filter::Gt("dict_u8".into(), "u20".into())),
        (
            "dict_u8_in4",
            Filter::In(
                "dict_u8".into(),
                vec!["u01".into(), "u07".into(), "u15".into(), "u30".into()],
            ),
        ),
        ("dict_u16_eq", Filter::Eq("dict_u16".into(), "w123".into())),
        ("dict_u16_gte", Filter::Gte("dict_u16".into(), "w200".into())),
        (
            "dict_u16_in4",
            Filter::In(
                "dict_u16".into(),
                vec!["w010".into(), "w100".into(), "w200".into(), "w299".into()],
            ),
        ),
        (
            "compound_and",
            Filter::And(vec![
                Filter::Lt("score".into(), 60.0.into()),
                Filter::Eq("bool_attr".into(), true.into()),
                Filter::In(
                    "dict_u8".into(),
                    vec!["u01".into(), "u07".into(), "u15".into(), "u30".into()],
                ),
            ]),
        ),
        (
            "compound_or",
            Filter::Or(vec![
                Filter::Lt("score".into(), 10.0.into()),
                Filter::Eq("for_u8".into(), 5i64.into()),
                Filter::Gt("dict_u16".into(), "w200".into()),
            ]),
        ),
        (
            "compound_not",
            Filter::Not(Box::new(Filter::Eq("bool_attr".into(), false.into()))),
        ),
        (
            "compound_mixed",
            Filter::And(vec![
                Filter::Gte("for_u16".into(), 30_000i64.into()),
                Filter::Lt("full_i64".into(), 100_000_000_000_000_000i64.into()),
                Filter::NotEq("dict_u16".into(), "w123".into()),
            ]),
        ),
    ]
}

fn candidate_rows(batch: usize, per_block: usize, rows: usize) -> Vec<RowId> {
    let mut out = Vec::with_capacity(batch);
    let mut block = 0u32;
    while out.len() < batch {
        for slot in 0..per_block.min(256) {
            if out.len() == batch {
                break;
            }
            let local = (block << 8) | slot as u32;
            if local as usize >= rows {
                break;
            }
            out.push(RowId::new(0, local));
        }
        block += 1;
        if (block as usize) * 256 >= rows {
            break;
        }
    }
    out
}

fn run_layer2(rows: usize, l2_iters: usize) {
    let (_dir, collection, row_values) = build_collection(rows);
    let filters = layer2_filters();
    let batch_sizes = [64usize, 256, 512];
    let clusterings = [(4usize, "sparse"), (32, "medium"), (256, "dense")];
    println!(
        "\nLayer 2: ColumnFilter::match_candidates warm-cache collection (rows={rows}, blocks={}, iters={l2_iters})",
        rows.div_ceil(256)
    );
    println!(
        "{:<15} {:>5} {:<7} {:>10} {:>9} {:>7}",
        "filter", "batch", "cluster", "us/call", "ns/row", "hits"
    );
    for (name, filter) in &filters {
        for &(per_block, cluster_name) in &clusterings {
            for &batch in &batch_sizes {
                let rows_batch = candidate_rows(batch, per_block, rows);
                let got = collection
                    .match_column_filter_candidates(filter, &rows_batch)
                    .unwrap()
                    .expect("filter should compile to columnar evaluation");
                let mut hits = 0usize;
                for (&row, cell) in rows_batch.iter().zip(got.iter()) {
                    let expected = filter.matches(&row_attributes(
                        &row_values[row.local() as usize],
                    ));
                    assert_eq!(
                        *cell,
                        Some(expected),
                        "oracle mismatch filter={name} cluster={cluster_name} batch={batch} row={row:?}"
                    );
                    if expected {
                        hits += 1;
                    }
                }
                // Warm up caches / dictionaries.
                for _ in 0..3 {
                    let _ = std::hint::black_box(
                        collection
                            .match_column_filter_candidates(filter, &rows_batch)
                            .unwrap(),
                    );
                }
                let mut best = f64::INFINITY;
                for _ in 0..3 {
                    let start = Instant::now();
                    for _ in 0..l2_iters {
                        let out = std::hint::black_box(
                            collection
                                .match_column_filter_candidates(filter, &rows_batch)
                                .unwrap(),
                        );
                        std::hint::black_box(out);
                    }
                    let us = start.elapsed().as_secs_f64() * 1e6 / l2_iters as f64;
                    best = best.min(us);
                }
                println!(
                    "{:<15} {:>5} {:<7} {:>10.2} {:>9.1} {:>7}",
                    name,
                    batch,
                    cluster_name,
                    best,
                    best * 1000.0 / batch as f64,
                    hits
                );
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let iters = arg_usize(&args, "--iters", 5000);
    let rows = arg_usize(&args, "--rows", 262_144);
    let l2_iters = arg_usize(&args, "--l2-iters", 100);
    run_layer1(iters);
    run_layer2(rows, l2_iters);
}
