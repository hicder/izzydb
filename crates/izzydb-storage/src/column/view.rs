//! Zero-copy column block view.

use izzydb_core::config::ROW_BLOCK_SIZE;
use izzydb_core::error::{Result, TreeError};
use izzydb_core::schema::{AttributeType, AttributeValue, ScalarValue};
use crate::codec::{encode_f64_ordered, encode_i64_ordered, encode_str_ordered};

use super::*;

/// Block-level dictionary-code view over a 256-slot `String` block, dispatched once per block.
///
/// The byte slices borrow the parsed [`ColumnBlockView`] payload directly: `U8` holds 256
/// one-byte codes, `U16` 512 little-endian `u16` bytes, and `U32` 1024 little-endian `u32` bytes.
///
/// ```text
/// match view.dict_codes() {
///     Some(DictBlockCodes::Const(code)) => ..., // width 0, same code in every present slot
///     Some(DictBlockCodes::U8(bytes)) => ...,   // bytes[slot] as u32
///     _ => ...,
/// }
/// ```
#[derive(Debug, Clone, Copy)]
pub enum DictBlockCodes<'a> {
    /// A dictionary-coded block with no present slots.
    Empty,
    /// A constant block (`width == 0`): every present slot has this code.
    Const(u32),
    /// One-byte codes per slot (256 bytes).
    U8(&'a [u8]),
    /// Two-byte little-endian codes per slot (512 bytes).
    U16(&'a [u8]),
    /// Four-byte little-endian codes per slot (1024 bytes).
    U32(&'a [u8]),
}

impl DictBlockCodes<'_> {
    /// Read the dictionary code for `slot`, or `None` for an empty block.
    ///
    /// Callers that process a whole block should match the variant outside the slot loop;
    /// this helper is for mixed per-row paths.
    #[inline(always)]
    pub fn code_at(self, slot: u8) -> Option<u32> {
        match self {
            Self::Empty => None,
            Self::Const(code) => Some(code),
            Self::U8(bytes) => bytes.get(slot as usize).map(|&b| b as u32),
            Self::U16(bytes) => {
                let off = slot as usize * 2;
                bytes
                    .get(off..off + 2)
                    .map(|b| u16::from_le_bytes([b[0], b[1]]) as u32)
            }
            Self::U32(bytes) => {
                let off = slot as usize * 4;
                bytes
                    .get(off..off + 4)
                    .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            }
        }
    }
}

/// Typed zero-copy view of a 256-slot `Int` block payload.
///
/// Exposes the physical encoding (constant, frame-of-reference with narrow unsigned deltas,
/// or full-width little-endian values) so filter evaluation can dispatch once per block and
/// run width-specialized SIMD kernels without touching raw payload bytes.
///
/// ```text
/// match view.int_values() {
///     Some(IntBlockValues::ForU8 { base, deltas }) => { /* base + deltas[slot] */ }
///     Some(IntBlockValues::Full(bytes)) => { /* 256 little-endian i64 values */ }
///     _ => { /* not an Int block, or empty */ }
/// }
/// ```
#[derive(Debug, Clone, Copy)]
pub enum IntBlockValues<'a> {
    /// An empty `Int` block with no present slots (`present_count == 0`).
    Empty,
    /// A constant frame-of-reference block (`width == 0`): every present slot has this value.
    Const(i64),
    /// Frame-of-reference block storing one-byte unsigned deltas from `base`.
    ForU8 {
        /// Minimum value added to each delta.
        base: i64,
        /// 256 unsigned one-byte deltas indexed by slot.
        deltas: &'a [u8],
    },
    /// Frame-of-reference block storing little-endian `u16` deltas from `base`.
    ForU16 {
        /// Minimum value added to each delta.
        base: i64,
        /// 256 little-endian `u16` deltas (512 bytes) indexed by slot.
        deltas: &'a [u8],
    },
    /// Frame-of-reference block storing little-endian `u32` deltas from `base`.
    ForU32 {
        /// Minimum value added to each delta.
        base: i64,
        /// 256 little-endian `u32` deltas (1024 bytes) indexed by slot.
        deltas: &'a [u8],
    },
    /// Full-width block storing 256 little-endian `i64` values (2048 bytes).
    Full(&'a [u8]),
}

/// Typed zero-copy view of a 256-slot `Uint` block payload.
///
/// Exposes the physical encoding (constant, frame-of-reference with narrow unsigned deltas,
/// or full-width little-endian values) so filter evaluation can dispatch once per block and
/// run width-specialized SIMD kernels without touching raw payload bytes.
///
/// ```text
/// match view.uint_values() {
///     Some(UintBlockValues::ForU16 { base, deltas }) => { /* base + deltas[slot] */ }
///     Some(UintBlockValues::Full(bytes)) => { /* 256 little-endian u64 values */ }
///     _ => { /* not a Uint block, or empty */ }
/// }
/// ```
#[derive(Debug, Clone, Copy)]
pub enum UintBlockValues<'a> {
    /// An empty `Uint` block with no present slots (`present_count == 0`).
    Empty,
    /// A constant frame-of-reference block (`width == 0`): every present slot has this value.
    Const(u64),
    /// Frame-of-reference block storing one-byte unsigned deltas from `base`.
    ForU8 {
        /// Minimum value added to each delta.
        base: u64,
        /// 256 unsigned one-byte deltas indexed by slot.
        deltas: &'a [u8],
    },
    /// Frame-of-reference block storing little-endian `u16` deltas from `base`.
    ForU16 {
        /// Minimum value added to each delta.
        base: u64,
        /// 256 little-endian `u16` deltas (512 bytes) indexed by slot.
        deltas: &'a [u8],
    },
    /// Frame-of-reference block storing little-endian `u32` deltas from `base`.
    ForU32 {
        /// Minimum value added to each delta.
        base: u64,
        /// 256 little-endian `u32` deltas (1024 bytes) indexed by slot.
        deltas: &'a [u8],
    },
    /// Full-width block storing 256 little-endian `u64` values (2048 bytes).
    Full(&'a [u8]),
}

/// Zero-copy borrowed view over an encoded 256-slot `ColumnBlock`.
#[derive(Debug, Clone, Copy)]
pub struct ColumnBlockView<'a> {
    pub attr_type: AttributeType,
    pub width: u8,
    pub flags: u8,
    pub present_count: u16,
    pub(super) present: [u64; 4],
    pub(super) payload: &'a [u8],
}

impl<'a> ColumnBlockView<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        if bytes.len() < COL_HEADER_LEN {
            return Err(TreeError::CorruptedData("ColumnBlock header truncated".into()));
        }
        if bytes[0] != COLUMN_BLOCK_VERSION {
            return Err(TreeError::CorruptedData(format!(
                "unsupported ColumnBlock version: {}",
                bytes[0]
            )));
        }
        let attr_type = AttributeType::from_u8(bytes[1])?;
        let width = bytes[2];
        let flags = bytes[3];
        let present_count = u16::from_le_bytes(bytes[4..6].try_into().unwrap());
        let reserved = u16::from_le_bytes(bytes[6..8].try_into().unwrap());
        if reserved != 0 {
            return Err(TreeError::CorruptedData(
                "invalid ColumnBlock reserved bytes".into(),
            ));
        }

        let all_present = (flags & COL_FLAG_ALL_PRESENT) != 0;
        let mut off = COL_HEADER_LEN;
        let present = if all_present {
            [u64::MAX; 4]
        } else {
            if off + 32 > bytes.len() {
                return Err(TreeError::CorruptedData(
                    "ColumnBlock present bitmap truncated".into(),
                ));
            }
            let mut bm = [0u64; 4];
            for (i, w) in bm.iter_mut().enumerate() {
                let s = off + i * 8;
                *w = u64::from_le_bytes(bytes[s..s + 8].try_into().unwrap());
            }
            off += 32;
            bm
        };

        let payload = &bytes[off..];
        Self::validate_payload(attr_type, width, flags, present_count, payload)?;
        Ok(Self {
            attr_type,
            width,
            flags,
            present_count,
            present,
            payload,
        })
    }

    pub(super) fn validate_payload(
        attr_type: AttributeType,
        width: u8,
        flags: u8,
        present_count: u16,
        payload: &[u8],
    ) -> Result<()> {
        let is_for = (flags & COL_FLAG_FOR) != 0;
        let is_dict = (flags & COL_FLAG_DICT) != 0;
        let is_fsst = (flags & COL_FLAG_FSST) != 0;
        if is_dict && attr_type != AttributeType::String {
            return Err(TreeError::CorruptedData(format!(
                "COL_FLAG_DICT set on non-String ColumnBlock kind {attr_type:?}"
            )));
        }
        if is_fsst && attr_type != AttributeType::String {
            return Err(TreeError::CorruptedData(format!(
                "COL_FLAG_FSST set on non-String ColumnBlock kind {attr_type:?}"
            )));
        }
        if is_dict && is_fsst {
            return Err(TreeError::CorruptedData(
                "COL_FLAG_DICT and COL_FLAG_FSST are mutually exclusive".into(),
            ));
        }
        if is_fsst && width != 0 {
            return Err(TreeError::CorruptedData(format!(
                "FSST ColumnBlock width must be 0, got {width}"
            )));
        }
        let expect_len = match attr_type {
            AttributeType::Bool => 32,
            AttributeType::Int | AttributeType::Uint => {
                if present_count == 0 && !is_for && width == 0 {
                    0
                } else if is_for {
                    match width {
                        0 => 8,
                        1 | 2 | 4 => 8 + ROW_BLOCK_SIZE * width as usize,
                        _ => {
                            return Err(TreeError::CorruptedData(format!(
                                "invalid ColumnBlock FOR width: {width}"
                            )));
                        }
                    }
                } else if width == 8 {
                    ROW_BLOCK_SIZE * 8
                } else {
                    return Err(TreeError::CorruptedData(format!(
                        "invalid ColumnBlock integer width: {width}"
                    )));
                }
            }
            AttributeType::Float => ROW_BLOCK_SIZE * 8,
            AttributeType::String => {
                if is_dict {
                    if present_count == 0 && width != 0 {
                        return Err(TreeError::CorruptedData(
                            "empty dictionary ColumnBlock must have width 0".into(),
                        ));
                    }
                    let expect_len = match width {
                        0 => {
                            if present_count == 0 {
                                0
                            } else {
                                4
                            }
                        }
                        1 => ROW_BLOCK_SIZE,
                        2 => ROW_BLOCK_SIZE * 2,
                        4 => ROW_BLOCK_SIZE * 4,
                        _ => {
                            return Err(TreeError::CorruptedData(format!(
                                "invalid dictionary ColumnBlock width: {width}"
                            )));
                        }
                    };
                    if payload.len() != expect_len {
                        return Err(TreeError::CorruptedData(format!(
                            "dictionary ColumnBlock payload length {} != expected {}",
                            payload.len(),
                            expect_len
                        )));
                    }
                    return Ok(());
                }
                let hdr = (ROW_BLOCK_SIZE + 1) * 4;
                if payload.len() < hdr {
                    return Err(TreeError::CorruptedData(
                        "ColumnBlock String offsets truncated".into(),
                    ));
                }
                let data_len =
                    read_u32_at(payload, ROW_BLOCK_SIZE * 4) as usize;
                if payload.len() != hdr + data_len {
                    return Err(TreeError::CorruptedData(
                        "ColumnBlock String payload length mismatch".into(),
                    ));
                }
                return Ok(());
            }
            AttributeType::IntArray | AttributeType::UintArray => {
                let hdr = (ROW_BLOCK_SIZE + 1) * 4;
                if payload.len() < hdr {
                    return Err(TreeError::CorruptedData(
                        "ColumnBlock array offsets truncated".into(),
                    ));
                }
                let elems = read_u32_at(payload, ROW_BLOCK_SIZE * 4) as usize;
                if payload.len() != hdr + elems * 8 {
                    return Err(TreeError::CorruptedData(
                        "ColumnBlock numeric array payload length mismatch".into(),
                    ));
                }
                return Ok(());
            }
            AttributeType::StringArray => {
                let hdr = (ROW_BLOCK_SIZE + 1) * 4;
                if payload.len() < hdr {
                    return Err(TreeError::CorruptedData(
                        "ColumnBlock StringArray offsets truncated".into(),
                    ));
                }
                let total_elems = read_u32_at(payload, ROW_BLOCK_SIZE * 4) as usize;
                let str_offs_bytes = (total_elems + 1) * 4;
                if payload.len() < hdr + str_offs_bytes {
                    return Err(TreeError::CorruptedData(
                        "ColumnBlock StringArray string offsets truncated".into(),
                    ));
                }
                let data_len =
                    read_u32_at(payload, hdr + total_elems * 4) as usize;
                if payload.len() != hdr + str_offs_bytes + data_len {
                    return Err(TreeError::CorruptedData(
                        "ColumnBlock StringArray data length mismatch".into(),
                    ));
                }
                return Ok(());
            }
        };
        if payload.len() != expect_len {
            return Err(TreeError::CorruptedData(format!(
                "ColumnBlock {:?} payload length {} != expected {}",
                attr_type,
                payload.len(),
                expect_len
            )));
        }
        Ok(())
    }

    #[inline]
    pub fn present_mask(&self) -> [u64; 4] {
        self.present
    }

    #[inline]
    pub fn is_present(&self, slot: u8) -> bool {
        let s = slot as usize;
        ((self.present[s >> 6] >> (s & 63)) & 1) != 0
    }

    #[inline]
    pub fn get_bool(&self, slot: u8) -> Option<bool> {
        if !self.is_present(slot) || self.attr_type != AttributeType::Bool {
            return None;
        }
        let s = slot as usize;
        let off = (s >> 6) * 8;
        let w = u64::from_le_bytes(self.payload[off..off + 8].try_into().unwrap());
        Some(((w >> (s & 63)) & 1) != 0)
    }

    #[inline]
    pub fn get_i64(&self, slot: u8) -> Option<i64> {
        if !self.is_present(slot) || self.attr_type != AttributeType::Int {
            return None;
        }
        let s = slot as usize;
        let is_for = (self.flags & COL_FLAG_FOR) != 0;
        if is_for {
            let base = i64::from_le_bytes(self.payload[0..8].try_into().unwrap());
            let delta = match self.width {
                0 => 0i64,
                1 => self.payload[8 + s] as i64,
                2 => u16::from_le_bytes(self.payload[8 + s * 2..10 + s * 2].try_into().unwrap())
                    as i64,
                4 => u32::from_le_bytes(self.payload[8 + s * 4..12 + s * 4].try_into().unwrap())
                    as i64,
                _ => unreachable!(),
            };
            Some(base.wrapping_add(delta))
        } else {
            let off = s * 8;
            Some(i64::from_le_bytes(
                self.payload[off..off + 8].try_into().unwrap(),
            ))
        }
    }

    #[inline]
    pub fn get_u64(&self, slot: u8) -> Option<u64> {
        if !self.is_present(slot) || self.attr_type != AttributeType::Uint {
            return None;
        }
        let s = slot as usize;
        let is_for = (self.flags & COL_FLAG_FOR) != 0;
        if is_for {
            let base = u64::from_le_bytes(self.payload[0..8].try_into().unwrap());
            let delta = match self.width {
                0 => 0u64,
                1 => self.payload[8 + s] as u64,
                2 => u16::from_le_bytes(self.payload[8 + s * 2..10 + s * 2].try_into().unwrap())
                    as u64,
                4 => u32::from_le_bytes(self.payload[8 + s * 4..12 + s * 4].try_into().unwrap())
                    as u64,
                _ => unreachable!(),
            };
            Some(base.wrapping_add(delta))
        } else {
            let off = s * 8;
            Some(u64::from_le_bytes(
                self.payload[off..off + 8].try_into().unwrap(),
            ))
        }
    }

    #[inline]
    pub fn get_f64(&self, slot: u8) -> Option<f64> {
        if !self.is_present(slot) || self.attr_type != AttributeType::Float {
            return None;
        }
        let off = (slot as usize) * 8;
        let bits = u64::from_le_bytes(self.payload[off..off + 8].try_into().unwrap());
        Some(f64::from_bits(bits))
    }

    /// Whether this block uses dictionary-coded `String` payloads.
    #[inline]
    pub fn is_dict(&self) -> bool {
        self.attr_type == AttributeType::String && (self.flags & COL_FLAG_DICT) != 0
    }

    /// Whether this block uses FSST-compressed `String` payloads.
    #[inline]
    pub fn is_fsst(&self) -> bool {
        self.attr_type == AttributeType::String && (self.flags & COL_FLAG_FSST) != 0
    }

    /// Compressed FSST byte slice for a present `slot` on an FSST block, in O(1).
    ///
    /// Returns `None` for absent slots and for non-FSST blocks. Equality filters compare
    /// these slices directly against `ColumnFsstTable::compress(literal)` output.
    #[inline]
    pub fn fsst_bytes_at(&self, slot: u8) -> Option<&'a [u8]> {
        if !self.is_fsst() || !self.is_present(slot) {
            return None;
        }
        self.raw_str_slice(slot)
    }

    fn fsst_table_or_err(fsst: Option<&ColumnFsstTable>) -> Result<&ColumnFsstTable> {
        fsst.ok_or_else(|| {
            TreeError::CorruptedData(
                "FSST-encoded ColumnBlock requires a ColumnFsstTable".into(),
            )
        })
    }

    /// Expose the block's dictionary codes as a width-specialized slice view.
    ///
    /// Returns `None` for non-dictionary blocks. Query operators call this once per block, then
    /// dispatch on the code width outside the 256-slot loop.
    #[inline]
    pub fn dict_codes(&self) -> Option<DictBlockCodes<'a>> {
        if !self.is_dict() {
            return None;
        }
        if self.present_count == 0 {
            return Some(DictBlockCodes::Empty);
        }
        Some(match self.width {
            0 => DictBlockCodes::Const(read_u32_at(self.payload, 0)),
            1 => DictBlockCodes::U8(&self.payload[..ROW_BLOCK_SIZE]),
            2 => DictBlockCodes::U16(&self.payload[..ROW_BLOCK_SIZE * 2]),
            4 => DictBlockCodes::U32(&self.payload[..ROW_BLOCK_SIZE * 4]),
            _ => return None,
        })
    }

    /// Load the block's `Bool` value bitmap (`true` bits) as four `u64` words.
    ///
    /// Returns `None` for non-`Bool` blocks. Callers still mask with the block's present
    /// bitmap so absent slots are never treated as `false`.
    ///
    /// ```text
    /// let values = view.bool_values_mask().unwrap();
    /// let present = view.present_mask();
    /// let true_mask = [values[0] & present[0], values[1] & present[1], values[2] & present[2], values[3] & present[3]];
    /// ```
    #[inline(always)]
    pub fn bool_values_mask(&self) -> Option<[u64; 4]> {
        if self.attr_type != AttributeType::Bool {
            return None;
        }
        let mut out = [0u64; 4];
        for (i, w) in out.iter_mut().enumerate() {
            let off = i * 8;
            *w = u64::from_le_bytes(self.payload[off..off + 8].try_into().unwrap());
        }
        Some(out)
    }

    /// Expose the block's `Int` payload as a width-specialized view.
    ///
    /// Returns `None` for non-`Int` blocks, and [`IntBlockValues::Empty`] for an empty
    /// non-FOR block. Frame-of-reference deltas borrow the payload directly.
    #[inline(always)]
    pub fn int_values(&self) -> Option<IntBlockValues<'a>> {
        if self.attr_type != AttributeType::Int {
            return None;
        }
        if (self.flags & COL_FLAG_FOR) != 0 {
            let base = i64::from_le_bytes(self.payload[0..8].try_into().unwrap());
            return Some(match self.width {
                0 => IntBlockValues::Const(base),
                1 => IntBlockValues::ForU8 {
                    base,
                    deltas: &self.payload[8..8 + ROW_BLOCK_SIZE],
                },
                2 => IntBlockValues::ForU16 {
                    base,
                    deltas: &self.payload[8..8 + ROW_BLOCK_SIZE * 2],
                },
                4 => IntBlockValues::ForU32 {
                    base,
                    deltas: &self.payload[8..8 + ROW_BLOCK_SIZE * 4],
                },
                _ => return None,
            });
        }
        match self.width {
            0 => Some(IntBlockValues::Empty),
            8 => Some(IntBlockValues::Full(&self.payload[..ROW_BLOCK_SIZE * 8])),
            _ => None,
        }
    }

    /// Expose the block's `Uint` payload as a width-specialized view.
    ///
    /// Returns `None` for non-`Uint` blocks, and [`UintBlockValues::Empty`] for an empty
    /// non-FOR block. Frame-of-reference deltas borrow the payload directly.
    #[inline(always)]
    pub fn uint_values(&self) -> Option<UintBlockValues<'a>> {
        if self.attr_type != AttributeType::Uint {
            return None;
        }
        if (self.flags & COL_FLAG_FOR) != 0 {
            let base = u64::from_le_bytes(self.payload[0..8].try_into().unwrap());
            return Some(match self.width {
                0 => UintBlockValues::Const(base),
                1 => UintBlockValues::ForU8 {
                    base,
                    deltas: &self.payload[8..8 + ROW_BLOCK_SIZE],
                },
                2 => UintBlockValues::ForU16 {
                    base,
                    deltas: &self.payload[8..8 + ROW_BLOCK_SIZE * 2],
                },
                4 => UintBlockValues::ForU32 {
                    base,
                    deltas: &self.payload[8..8 + ROW_BLOCK_SIZE * 4],
                },
                _ => return None,
            });
        }
        match self.width {
            0 => Some(UintBlockValues::Empty),
            8 => Some(UintBlockValues::Full(&self.payload[..ROW_BLOCK_SIZE * 8])),
            _ => None,
        }
    }

    /// Expose the raw little-endian `f64` payload of a `Float` block (2,048 bytes).
    ///
    /// Returns `None` for non-`Float` blocks.
    #[inline(always)]
    pub fn float_bytes(&self) -> Option<&'a [u8]> {
        if self.attr_type != AttributeType::Float {
            return None;
        }
        Some(&self.payload[..ROW_BLOCK_SIZE * 8])
    }

    /// Resolve a dictionary-coded string slot to its validated UTF-8 entry.
    #[inline]
    fn dict_str<'d>(&self, slot: u8, dict: Option<&'d ColumnDict>) -> Result<&'d str> {
        let dict = dict.ok_or_else(|| {
            TreeError::CorruptedData("dictionary-encoded ColumnBlock requires a ColumnDict".into())
        })?;
        let code = self.get_dict_code(slot).ok_or_else(|| {
            TreeError::CorruptedData(
                "dictionary-encoded ColumnBlock present slot missing code".into(),
            )
        })?;
        dict.get_str(code).ok_or_else(|| {
            TreeError::CorruptedData(format!(
                "ColumnBlock dictionary code {code} out of range for dictionary of {} entries",
                dict.len()
            ))
        })
    }

    /// Read the dictionary code stored for `slot`, if the block is dictionary-coded and the
    /// slot is present.
    #[inline]
    pub fn get_dict_code(&self, slot: u8) -> Option<u32> {
        if !self.is_dict() || !self.is_present(slot) || self.present_count == 0 {
            return None;
        }
        let s = slot as usize;
        match self.width {
            0 => Some(u32::from_le_bytes(self.payload[0..4].try_into().unwrap())),
            1 => Some(self.payload[s] as u32),
            2 => Some(
                u16::from_le_bytes(self.payload[s * 2..s * 2 + 2].try_into().unwrap()) as u32,
            ),
            4 => Some(u32::from_le_bytes(
                self.payload[s * 4..s * 4 + 4].try_into().unwrap(),
            )),
            _ => None,
        }
    }

    #[inline]
    fn raw_str_slice(&self, slot: u8) -> Option<&'a [u8]> {
        let s = slot as usize;
        let start = read_u32_at(self.payload, s * 4) as usize;
        let end = read_u32_at(self.payload, (s + 1) * 4) as usize;
        let data = &self.payload[(ROW_BLOCK_SIZE + 1) * 4..];
        Some(&data[start..end])
    }

    #[inline]
    pub fn get_str(&self, slot: u8) -> Option<&'a [u8]> {
        if !self.is_present(slot) || self.attr_type != AttributeType::String {
            return None;
        }
        if self.is_dict() {
            panic!("ColumnBlockView::get_str called on a dictionary-encoded block without a ColumnDict");
        }
        if self.is_fsst() {
            panic!("ColumnBlockView::get_str called on an FSST-encoded block without a ColumnFsstTable");
        }
        self.raw_str_slice(slot)
    }

    /// Read a string slot, resolving dictionary codes through `dict` for dictionary-coded blocks.
    /// Raw blocks ignore `dict`. Errors if a dictionary-coded block is missing its dictionary or
    /// its code is out of range.
    #[inline]
    pub fn get_str_with_dict<'b>(
        &'b self,
        slot: u8,
        dict: Option<&'b ColumnDict>,
    ) -> Result<Option<&'b [u8]>> {
        if !self.is_present(slot) || self.attr_type != AttributeType::String {
            return Ok(None);
        }
        if self.is_fsst() {
            return Err(TreeError::CorruptedData(
                "FSST-encoded ColumnBlock requires a ColumnFsstTable (decode the slot instead of borrowing its bytes)"
                    .into(),
            ));
        }
        if self.is_dict() {
            let dict = dict.ok_or_else(|| {
                TreeError::CorruptedData(
                    "dictionary-encoded ColumnBlock requires a ColumnDict".into(),
                )
            })?;
            let code = self.get_dict_code(slot).ok_or_else(|| {
                TreeError::CorruptedData(
                    "dictionary-encoded ColumnBlock present slot missing code".into(),
                )
            })?;
            let bytes = dict.get(code).ok_or_else(|| {
                TreeError::CorruptedData(format!(
                    "ColumnBlock dictionary code {code} out of range for dictionary of {} entries",
                    dict.len()
                ))
            })?;
            Ok(Some(bytes))
        } else {
            Ok(self.raw_str_slice(slot))
        }
    }

    #[inline]
    pub fn get_scalar(&self, slot: u8) -> Result<ScalarValue> {
        self.get_scalar_with_dict(slot, None)
    }

    /// Like [`Self::get_scalar`], resolving dictionary-coded `String` slots through `dict`.
    #[inline]
    pub fn get_scalar_with_dict(
        &self,
        slot: u8,
        dict: Option<&ColumnDict>,
    ) -> Result<ScalarValue> {
        if !self.is_present(slot) {
            return Ok(ScalarValue::Null);
        }
        match self.attr_type {
            AttributeType::Bool => Ok(ScalarValue::Bool(self.get_bool(slot).unwrap())),
            AttributeType::Int => Ok(ScalarValue::Int(self.get_i64(slot).unwrap())),
            AttributeType::Uint => Ok(ScalarValue::Uint(self.get_u64(slot).unwrap())),
            AttributeType::Float => Ok(ScalarValue::Float(self.get_f64(slot).unwrap())),
            AttributeType::String => {
                if self.is_dict() {
                    Ok(ScalarValue::String(self.dict_str(slot, dict)?.to_owned()))
                } else if self.is_fsst() {
                    Err(TreeError::CorruptedData(
                        "FSST-encoded ColumnBlock requires a ColumnFsstTable (use get_scalar_with_dict_fsst)"
                            .into(),
                    ))
                } else {
                    let bytes = self
                        .get_str(slot)
                        .expect("present slot must yield string bytes");
                    let st = std::str::from_utf8(bytes).map_err(|e| {
                        TreeError::CorruptedData(format!("column string utf8: {e}"))
                    })?;
                    Ok(ScalarValue::String(st.to_owned()))
                }
            }
            AttributeType::IntArray | AttributeType::UintArray | AttributeType::StringArray => {
                Ok(ScalarValue::Null)
            }
        }
    }

    /// Like [`Self::get_scalar_with_dict`], also resolving FSST-compressed `String` slots
    /// through `fsst`. Raw/dictionary blocks ignore `fsst`.
    #[inline]
    pub fn get_scalar_with_dict_fsst(
        &self,
        slot: u8,
        dict: Option<&ColumnDict>,
        fsst: Option<&ColumnFsstTable>,
    ) -> Result<ScalarValue> {
        if !self.is_present(slot) {
            return Ok(ScalarValue::Null);
        }
        if self.attr_type == AttributeType::String && self.is_fsst() {
            let table = Self::fsst_table_or_err(fsst)?;
            let comp = self.fsst_bytes_at(slot).ok_or_else(|| {
                TreeError::CorruptedData("FSST-encoded ColumnBlock present slot missing bytes".into())
            })?;
            return Ok(ScalarValue::String(table.decompress_string(comp)?));
        }
        self.get_scalar_with_dict(slot, dict)
    }

    #[inline]
    pub fn get_numeric_f64(&self, slot: u8) -> Option<f64> {
        match self.attr_type {
            AttributeType::Int => self.get_i64(slot).map(|v| v as f64),
            AttributeType::Uint => self.get_u64(slot).map(|v| v as f64),
            AttributeType::Float => self.get_f64(slot),
            _ => None,
        }
    }

    /// Decode all 256 numeric slots into `out` (`0.0` for absent slots), returning `present` mask.
    pub fn decode_numeric_f64_block(&self, out: &mut [f64; ROW_BLOCK_SIZE]) -> [u64; 4] {
        match self.attr_type {
            AttributeType::Int => {
                for (s, dst) in out.iter_mut().enumerate() {
                    *dst = self.get_i64(s as u8).map_or(0.0, |v| v as f64);
                }
            }
            AttributeType::Uint => {
                for (s, dst) in out.iter_mut().enumerate() {
                    *dst = self.get_u64(s as u8).map_or(0.0, |v| v as f64);
                }
            }
            AttributeType::Float => {
                for (s, dst) in out.iter_mut().enumerate() {
                    *dst = self.get_f64(s as u8).unwrap_or(0.0);
                }
            }
            _ => {
                out.fill(0.0);
                return [0u64; 4];
            }
        }
        self.present
    }

    /// Encode each scalar (or array element) at `slot` using ordered key encoding (for facets).
    /// Calls `f` once per scalar or array element with the encoded byte slice.
    pub fn for_each_encoded_value(
        &self,
        slot: u8,
        buf: &mut Vec<u8>,
        f: impl FnMut(&[u8]),
    ) -> Result<()> {
        self.for_each_encoded_value_with_dict(slot, None, buf, f)
    }

    /// Like [`Self::for_each_encoded_value`], resolving dictionary-coded `String` slots via `dict`.
    pub fn for_each_encoded_value_with_dict(
        &self,
        slot: u8,
        dict: Option<&ColumnDict>,
        buf: &mut Vec<u8>,
        mut f: impl FnMut(&[u8]),
    ) -> Result<()> {
        if !self.is_present(slot) {
            return Ok(());
        }
        let s = slot as usize;
        match self.attr_type {
            AttributeType::Bool => {
                buf.clear();
                buf.push(u8::from(self.get_bool(slot).unwrap()));
                f(buf);
            }
            AttributeType::Int => {
                buf.clear();
                buf.extend_from_slice(&encode_i64_ordered(self.get_i64(slot).unwrap()));
                f(buf);
            }
            AttributeType::Uint => {
                buf.clear();
                buf.extend_from_slice(&self.get_u64(slot).unwrap().to_be_bytes());
                f(buf);
            }
            AttributeType::Float => {
                buf.clear();
                buf.extend_from_slice(
                    &encode_f64_ordered(self.get_f64(slot).unwrap()).unwrap_or([0xFF; 8]),
                );
                f(buf);
            }
            AttributeType::String => {
                let bytes = self
                    .get_str_with_dict(slot, dict)?
                    .expect("present slot must yield string bytes");
                buf.clear();
                encode_str_ordered(bytes, buf);
                f(buf);
            }
            AttributeType::IntArray => {
                let start = read_u32_at(self.payload, s * 4) as usize;
                let end = read_u32_at(self.payload, (s + 1) * 4) as usize;
                let base = (ROW_BLOCK_SIZE + 1) * 4;
                for idx in start..end {
                    let off = base + idx * 8;
                    let v = i64::from_le_bytes(self.payload[off..off + 8].try_into().unwrap());
                    buf.clear();
                    buf.extend_from_slice(&encode_i64_ordered(v));
                    f(buf);
                }
            }
            AttributeType::UintArray => {
                let start = read_u32_at(self.payload, s * 4) as usize;
                let end = read_u32_at(self.payload, (s + 1) * 4) as usize;
                let base = (ROW_BLOCK_SIZE + 1) * 4;
                for idx in start..end {
                    let off = base + idx * 8;
                    let v = u64::from_le_bytes(self.payload[off..off + 8].try_into().unwrap());
                    buf.clear();
                    buf.extend_from_slice(&v.to_be_bytes());
                    f(buf);
                }
            }
            AttributeType::StringArray => {
                let hdr = (ROW_BLOCK_SIZE + 1) * 4;
                let total_elems = read_u32_at(self.payload, ROW_BLOCK_SIZE * 4) as usize;
                let data_base = hdr + (total_elems + 1) * 4;
                let elem_start = read_u32_at(self.payload, s * 4) as usize;
                let elem_end = read_u32_at(self.payload, (s + 1) * 4) as usize;
                for ei in elem_start..elem_end {
                    let ss = read_u32_at(self.payload, hdr + ei * 4) as usize;
                    let se = read_u32_at(self.payload, hdr + (ei + 1) * 4) as usize;
                    buf.clear();
                    encode_str_ordered(&self.payload[data_base + ss..data_base + se], buf);
                    f(buf);
                }
            }
        }
        Ok(())
    }

    /// Like [`Self::for_each_encoded_value_with_dict`], also resolving FSST-compressed
    /// `String` slots through `fsst` (decoded into a scratch buffer per call).
    pub fn for_each_encoded_value_with_dict_fsst(
        &self,
        slot: u8,
        dict: Option<&ColumnDict>,
        fsst: Option<&ColumnFsstTable>,
        buf: &mut Vec<u8>,
        mut f: impl FnMut(&[u8]),
    ) -> Result<()> {
        if self.is_present(slot)
            && self.attr_type == AttributeType::String
            && self.is_fsst()
        {
            let table = Self::fsst_table_or_err(fsst)?;
            let comp = self.fsst_bytes_at(slot).ok_or_else(|| {
                TreeError::CorruptedData("FSST-encoded ColumnBlock present slot missing bytes".into())
            })?;
            // Remaining callers of this fallback are mixed/array paths; the scalar
            // hot paths count borrowed compressed slices instead. Decode into a
            // local scratch (no owned `Vec` return) and encode from the borrow.
            let mut scratch: Vec<u8> = Vec::new();
            let decoded = table.decompress_bytes_into(comp, &mut scratch)?;
            buf.clear();
            encode_str_ordered(decoded, buf);
            f(buf);
            return Ok(());
        }
        self.for_each_encoded_value_with_dict(slot, dict, buf, &mut f)
    }

    /// Decode any `slot` into an owned [`AttributeValue`] (for `Collection::get` / column reads).
    pub fn decode_attr_value(&self, slot: u8) -> Result<AttributeValue> {
        self.decode_attr_value_with_dict(slot, None)
    }

    /// Like [`Self::decode_attr_value`], resolving dictionary-coded `String` slots via `dict`.
    pub fn decode_attr_value_with_dict(
        &self,
        slot: u8,
        dict: Option<&ColumnDict>,
    ) -> Result<AttributeValue> {
        if !self.is_present(slot) {
            return Ok(AttributeValue::Null);
        }
        let s = slot as usize;
        match self.attr_type {
            AttributeType::Bool => Ok(AttributeValue::Bool(self.get_bool(slot).unwrap())),
            AttributeType::Int => Ok(AttributeValue::Int(self.get_i64(slot).unwrap())),
            AttributeType::Uint => Ok(AttributeValue::Uint(self.get_u64(slot).unwrap())),
            AttributeType::Float => Ok(AttributeValue::Float(self.get_f64(slot).unwrap())),
            AttributeType::String => {
                if self.is_dict() {
                    Ok(AttributeValue::String(self.dict_str(slot, dict)?.to_owned()))
                } else if self.is_fsst() {
                    Err(TreeError::CorruptedData(
                        "FSST-encoded ColumnBlock requires a ColumnFsstTable (use decode_attr_value_with_dict_fsst)"
                            .into(),
                    ))
                } else {
                    let bytes = self
                        .get_str(slot)
                        .expect("present slot must yield string bytes");
                    let st = std::str::from_utf8(bytes).map_err(|e| {
                        TreeError::CorruptedData(format!("column string utf8: {e}"))
                    })?;
                    Ok(AttributeValue::String(st.to_owned()))
                }
            }
            AttributeType::IntArray => {
                let start = read_u32_at(self.payload, s * 4) as usize;
                let end = read_u32_at(self.payload, (s + 1) * 4) as usize;
                let base = (ROW_BLOCK_SIZE + 1) * 4;
                let mut out = Vec::with_capacity(end - start);
                for idx in start..end {
                    let off = base + idx * 8;
                    out.push(i64::from_le_bytes(
                        self.payload[off..off + 8].try_into().unwrap(),
                    ));
                }
                Ok(AttributeValue::IntArray(out))
            }
            AttributeType::UintArray => {
                let start = read_u32_at(self.payload, s * 4) as usize;
                let end = read_u32_at(self.payload, (s + 1) * 4) as usize;
                let base = (ROW_BLOCK_SIZE + 1) * 4;
                let mut out = Vec::with_capacity(end - start);
                for idx in start..end {
                    let off = base + idx * 8;
                    out.push(u64::from_le_bytes(
                        self.payload[off..off + 8].try_into().unwrap(),
                    ));
                }
                Ok(AttributeValue::UintArray(out))
            }
            AttributeType::StringArray => {
                let hdr = (ROW_BLOCK_SIZE + 1) * 4;
                let total_elems = read_u32_at(self.payload, ROW_BLOCK_SIZE * 4) as usize;
                let data_base = hdr + (total_elems + 1) * 4;
                let elem_start = read_u32_at(self.payload, s * 4) as usize;
                let elem_end = read_u32_at(self.payload, (s + 1) * 4) as usize;
                let mut out = Vec::with_capacity(elem_end - elem_start);
                for ei in elem_start..elem_end {
                    let ss = read_u32_at(self.payload, hdr + ei * 4) as usize;
                    let se = read_u32_at(self.payload, hdr + (ei + 1) * 4) as usize;
                    let st = std::str::from_utf8(&self.payload[data_base + ss..data_base + se])
                        .map_err(|e| {
                            TreeError::CorruptedData(format!("column string_array utf8: {e}"))
                        })?;
                    out.push(st.to_owned());
                }
                Ok(AttributeValue::StringArray(out))
            }
        }
    }
}

impl<'a> ColumnBlockView<'a> {
    /// Like [`ColumnBlockView::decode_attr_value_with_dict`], also resolving
    /// FSST-compressed `String` slots through `fsst`.
    pub fn decode_attr_value_with_dict_fsst(
        &self,
        slot: u8,
        dict: Option<&ColumnDict>,
        fsst: Option<&ColumnFsstTable>,
    ) -> Result<AttributeValue> {
        if self.is_present(slot)
            && self.attr_type == AttributeType::String
            && self.is_fsst()
        {
            let table = Self::fsst_table_or_err(fsst)?;
            let comp = self.fsst_bytes_at(slot).ok_or_else(|| {
                TreeError::CorruptedData("FSST-encoded ColumnBlock present slot missing bytes".into())
            })?;
            return Ok(AttributeValue::String(table.decompress_string(comp)?));
        }
        self.decode_attr_value_with_dict(slot, dict)
    }
}

#[inline]
pub(super) fn read_u32_at(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}
