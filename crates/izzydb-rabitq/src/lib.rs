//! 1-bit, inline 2-bit extended, and 4-bit RaBitQ quantization, randomized FWHT rotation,
//! and SIMD leaf/chunk scoring for `izzydb`.

pub mod quantizer;
pub mod simd;

pub use quantizer::{
    EncodeScratch, LeafQueryState, Quantized4BitQuery, QuantizedEntry, QuantizedQueryBits,
    QuantizedQueryMeta, QueryScratch, RABITQ_ERROR_CONFIDENCE, RABITQ_EX1_ERROR_CONFIDENCE,
    RabitqQuantizer, error_factor_from_factors, ex1_error_factor,
    pack_4bit_query, pack_query_bits_from_diff_bytes_into, pack_query_bits_into,
    pack_query_values, pack_query_values_from_diff_bytes, pack_query_values_from_diff_f32,
    query_error_factor,
};
pub use simd::{
    FastscanEx1RefineParams, FastscanLeafScoreParams, FastscanRowIds, FastscanSlotCandidate,
    LeafCandidate, RabitqLeafScoreParams, refine_ex1_candidate, refine_ex1_fastscan_slots,
    score_leaf_fastscan, score_leaf_fastscan_masked, score_leaf_fastscan_slots_masked,
    score_leaf_rabitq, score_leaf_rabitq_masked, score_packed_4bit_batch,
    score_packed_4bit_slot,
};
