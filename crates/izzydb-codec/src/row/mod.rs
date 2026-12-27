//! Packed row format v3 (`cf_records 0x01`): writer, zero-copy view, raw scalar comparisons, decoding.

mod decode;
pub mod patch;
mod scalar;
mod view;
mod writer;

pub use decode::*;
pub use patch::*;
pub use scalar::*;
pub use view::*;
use decode::decode_payload_value;
use scalar::{raw_cmp_scalar, raw_contains_scalar, raw_eq_scalar};
use writer::ByteReader;
pub use writer::encode_row;
