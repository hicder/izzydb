//! 256-row columnar block codec (`cf_columns`).
//!
//! Wire layout (`storage-format.md` §4.4):
//! - Header (8 B): `[version u8 = 1][kind u8][width u8][flags u8][present_count u16 LE][reserved u16 = 0]`
//!   - `kind`: matches `AttributeType as u8` (`1=String, 2=Int, 3=Uint, 4=Float, 5=Bool, 6=StringArray, 7=IntArray, 8=UintArray`)
//!   - `flags & 0x01`: `ALL_PRESENT` (`present: [u64; 4]` LE bitmap omitted when all 256 slots present)
//!   - `flags & 0x02`: `FOR` (frame-of-reference base `u64`/`i64` LE preceding narrow deltas `width` in `0/1/2/4`)
//!   - `flags & 0x04`: `DICT` (dictionary-coded String block; payload is `0/1/2/4`-byte codes)
//!   - `flags & 0x08`: `FSST` (FSST-compressed String block; payload matches raw String blocks
//!     except the byte arena holds FSST-compressed slices from the chunk `ColumnFsstTable`)
//! - Present bitmap (32 B `[u64; 4]` LE, unless `ALL_PRESENT`)
//! - Payload per `kind` (slot-indexed over `0..256`).

use izzydb_core::config::ROW_BLOCK_SIZE;
use izzydb_core::schema::AttributeType;

mod builder;
mod dict;
mod dict_builder;
mod fsst;
mod fsst_builder;
mod patch;
pub mod simd;
mod view;
#[cfg(test)]
mod tests;

pub use builder::*;
pub use dict::*;
pub use dict_builder::*;
pub use fsst::*;
pub use fsst_builder::*;
pub use patch::*;
pub use view::*;

pub const COLUMN_BLOCK_VERSION: u8 = 1;
const COL_HEADER_LEN: usize = 8;
const COL_FLAG_ALL_PRESENT: u8 = 0x01;
const COL_FLAG_FOR: u8 = 0x02;
/// Header flag bit marking a dictionary-coded `String` block (`width` is code width in bytes).
pub const COL_FLAG_DICT: u8 = 0x04;
/// Header flag bit marking an FSST-compressed `String` block (mutually exclusive with `DICT`).
pub const COL_FLAG_FSST: u8 = 0x08;

/// Encode a dictionary-coded `String` `ColumnBlock` from per-slot present mask and codes.
///
/// Chooses the minimal payload width: `0` (4-byte constant code when all present slots share one
/// code, or an empty payload when no slot is present), `1`, `2`, or `4` bytes per slot. Absent
/// slots are encoded as code `0` in wide payloads.
pub(super) fn encode_dict_block(
    present: [u64; 4],
    present_count: u16,
    codes: &[u32; ROW_BLOCK_SIZE],
) -> Vec<u8> {
    let all_present = present_count == ROW_BLOCK_SIZE as u16;
    let base_flags = if all_present { COL_FLAG_ALL_PRESENT } else { 0 };
    let mut any = false;
    let mut min_code = u32::MAX;
    let mut max_code = 0u32;
    for (slot, &code) in codes.iter().enumerate() {
        if ((present[slot >> 6] >> (slot & 63)) & 1) != 0 {
            any = true;
            min_code = min_code.min(code);
            max_code = max_code.max(code);
        }
    }
    let (width, const_code) = if !any {
        (0u8, None)
    } else if min_code == max_code {
        (0u8, Some(min_code))
    } else if max_code <= u8::MAX as u32 {
        (1u8, None)
    } else if max_code <= u16::MAX as u32 {
        (2u8, None)
    } else {
        (4u8, None)
    };
    let payload_len = if !any {
        0
    } else if width == 0 {
        4
    } else {
        ROW_BLOCK_SIZE * width as usize
    };
    let mut buf = Vec::with_capacity(
        COL_HEADER_LEN + if all_present { 0 } else { 32 } + payload_len,
    );
    buf.push(COLUMN_BLOCK_VERSION);
    buf.push(AttributeType::String.as_u8());
    buf.push(width);
    buf.push(base_flags | COL_FLAG_DICT);
    buf.extend_from_slice(&present_count.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    if !all_present {
        for &w in &present {
            buf.extend_from_slice(&w.to_le_bytes());
        }
    }
    if any {
        if width == 0 {
            buf.extend_from_slice(&const_code.unwrap().to_le_bytes());
        } else {
            for (slot, &code) in codes.iter().enumerate() {
                let c = if ((present[slot >> 6] >> (slot & 63)) & 1) != 0 {
                    code
                } else {
                    0
                };
                match width {
                    1 => buf.push(c as u8),
                    2 => buf.extend_from_slice(&(c as u16).to_le_bytes()),
                    4 => buf.extend_from_slice(&c.to_le_bytes()),
                    _ => unreachable!(),
                }
            }
        }
    }
    buf
}

/// Encode an FSST-compressed `String` `ColumnBlock` from per-slot compressed slices.
///
/// The payload layout matches raw `String` blocks exactly (`[u32; 257]` offsets plus a byte
/// arena), except each present slot's slice holds FSST-compressed bytes. `compressed[slot]`
/// must be `Some` exactly for present slots.
pub(super) fn encode_fsst_block(
    present: [u64; 4],
    present_count: u16,
    compressed: &[Option<Vec<u8>>; ROW_BLOCK_SIZE],
) -> Vec<u8> {
    let all_present = present_count == ROW_BLOCK_SIZE as u16;
    let base_flags = if all_present { COL_FLAG_ALL_PRESENT } else { 0 };
    let data_len: usize = compressed.iter().flatten().map(|b| b.len()).sum();
    let mut buf = Vec::with_capacity(
        COL_HEADER_LEN + if all_present { 0 } else { 32 } + (ROW_BLOCK_SIZE + 1) * 4 + data_len,
    );
    buf.push(COLUMN_BLOCK_VERSION);
    buf.push(AttributeType::String.as_u8());
    buf.push(0);
    buf.push(base_flags | COL_FLAG_FSST);
    buf.extend_from_slice(&present_count.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    if !all_present {
        for &w in &present {
            buf.extend_from_slice(&w.to_le_bytes());
        }
    }
    let mut offset = 0u32;
    for slot in compressed.iter() {
        buf.extend_from_slice(&offset.to_le_bytes());
        if let Some(bytes) = slot {
            offset += bytes.len() as u32;
        }
    }
    buf.extend_from_slice(&offset.to_le_bytes());
    for slot in compressed.iter().flatten() {
        buf.extend_from_slice(slot);
    }
    buf
}
