//! 1-bit RaBitQ quantization, randomized FWHT rotation, and SIMD popcount leaf scoring for `izzydb`.

pub mod quantizer;
pub mod simd;

pub use quantizer::{
    EncodeScratch, LeafQueryState, Quantized4BitQuery, QuantizedEntry, QuantizedQueryBits,
    QuantizedQueryMeta, QueryScratch, RABITQ_ERROR_CONFIDENCE, RabitqQuantizer,
    error_factor_from_factors, pack_4bit_query, pack_query_bits_from_diff_bytes_into,
    pack_query_bits_into, pack_query_values, pack_query_values_from_diff_bytes,
    query_error_factor,
};
pub use simd::{
    FastscanLeafScoreParams, LeafCandidate, RabitqLeafScoreParams, score_leaf_fastscan,
    score_leaf_fastscan_masked, score_leaf_rabitq, score_leaf_rabitq_masked,
    score_packed_4bit_batch, score_packed_4bit_slot,
};
