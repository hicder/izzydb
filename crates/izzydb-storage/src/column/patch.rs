//! `ColumnBlockPatch` merge operands for `cf_columns`.
//!
//! Binary format (v1):
//! ```text
//! [version: u8 = 0x01]
//! [mode: u8]          // 0 = Patch (overlay listed slots), 1 = Replace (unlisted slots -> Null)
//! [attr_type: u8]     // AttributeType::as_u8()
//! [flags: u8]         // 0x01 = values are u32 LE Dictionary codes (String blocks)
//!                     // 0x02 = values are FSST-compressed bytes (String blocks)
//! [count: u16 LE]     // number of slot updates (0..=256), strictly sorted by slot ascending
//! [slots: count * u8]
//! [present_bits: ceil(count / 8) bytes]  // bit i == 1 -> non-null value follows; 0 -> clear slot
//! [values...]         // compact typed values for non-null entries, in slot order
//! ```

use std::collections::BTreeMap;

use izzydb_core::config::ROW_BLOCK_SIZE;
use izzydb_core::error::{Result, TreeError};
use izzydb_core::schema::{AttributeType, AttributeValue};

use super::{ColumnBlockBuilder, ColumnBlockView};

pub const COLUMN_BLOCK_PATCH_VERSION: u8 = 0x01;
pub const COLUMN_BLOCK_PATCH_MODE_PATCH: u8 = 0;
pub const COLUMN_BLOCK_PATCH_MODE_REPLACE: u8 = 1;
/// Patch flags byte bit: non-null `String` entries are `u32 LE` dictionary codes.
pub const COLUMN_BLOCK_PATCH_FLAG_DICT_CODE: u8 = 0x01;
/// Patch flags byte bit: non-null `String` entries are FSST-compressed byte slices
/// (mutually exclusive with [`COLUMN_BLOCK_PATCH_FLAG_DICT_CODE`]).
pub const COLUMN_BLOCK_PATCH_FLAG_FSST: u8 = 0x02;

/// One decoded `ColumnBlockPatch` operand.
///
/// ```text
/// ColumnBlockPatch { mode_replace: false, attr_type: AttributeType::Int,
///                    entries: vec![(3, Some(AttributeValue::Int(9))), (7, None)] }
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnBlockPatch {
    /// `true` = Replace mode: slots not listed become `Null`.
    pub mode_replace: bool,
    /// Declared attribute type governing value encoding.
    pub attr_type: AttributeType,
    /// `(slot, value)` updates sorted by slot; `None` clears the slot to `Null`.
    pub entries: Vec<(u8, Option<AttributeValue>)>,
    /// `true` when non-null `String` entries carry dense dictionary codes encoded as
    /// `AttributeValue::Uint(code)` rather than raw string bytes.
    pub dict_codes: bool,
    /// `true` when non-null `String` entries carry FSST-compressed bytes in
    /// `fsst_entries` rather than raw string bytes (mutually exclusive with `dict_codes`).
    pub fsst_codes: bool,
    /// `(slot, compressed_bytes)` updates for FSST operands, sorted by slot; `None`
    /// clears the slot. Empty unless `fsst_codes` is set. Compressed bytes are opaque
    /// here (not valid UTF-8 in general), which is why they do not reuse `entries`.
    pub fsst_entries: Vec<(u8, Option<Vec<u8>>)>,
}

impl ColumnBlockPatch {
    /// Build a Patch-mode operand from `(slot, value)` updates (`Null` clears the slot).
    pub fn patch(attr_type: AttributeType, updates: &[(u8, AttributeValue)]) -> Self {
        let mut map: BTreeMap<u8, Option<AttributeValue>> = BTreeMap::new();
        for &(slot, ref val) in updates {
            map.insert(
                slot,
                if matches!(val, AttributeValue::Null) {
                    None
                } else {
                    Some(val.clone())
                },
            );
        }
        Self {
            mode_replace: false,
            attr_type,
            entries: map.into_iter().collect(),
            dict_codes: false,
            fsst_codes: false,
            fsst_entries: Vec::new(),
        }
    }

    /// Build a Replace-mode operand from `(slot, value)` updates (`Null` clears the slot;
    /// unlisted slots are also cleared at full-merge time).
    pub fn replace(attr_type: AttributeType, updates: &[(u8, AttributeValue)]) -> Self {
        let mut p = Self::patch(attr_type, updates);
        p.mode_replace = true;
        p
    }

    /// Build a Patch-mode `String` operand carrying `u32` dictionary codes (`None` clears slot).
    pub fn dict_patch(updates: &[(u8, Option<u32>)]) -> Self {
        let mut map: BTreeMap<u8, Option<AttributeValue>> = BTreeMap::new();
        for &(slot, code) in updates {
            map.insert(
                slot,
                code.map(|c| AttributeValue::Uint(c as u64)),
            );
        }
        Self {
            mode_replace: false,
            attr_type: AttributeType::String,
            entries: map.into_iter().collect(),
            dict_codes: true,
            fsst_codes: false,
            fsst_entries: Vec::new(),
        }
    }

    /// Build a Replace-mode `String` operand carrying `u32` dictionary codes.
    pub fn dict_replace(updates: &[(u8, Option<u32>)]) -> Self {
        let mut p = Self::dict_patch(updates);
        p.mode_replace = true;
        p
    }

    /// Build a Patch-mode `String` operand carrying FSST-compressed byte slices
    /// (`None` clears slot). The slices must come from the chunk's `ColumnFsstTable`;
    /// the merge operator overlays them without ever reading the table.
    pub fn fsst_patch(updates: &[(u8, Option<Vec<u8>>)]) -> Self {
        let mut map: BTreeMap<u8, Option<Vec<u8>>> = BTreeMap::new();
        for (slot, bytes) in updates {
            map.insert(*slot, bytes.clone());
        }
        Self {
            mode_replace: false,
            attr_type: AttributeType::String,
            entries: Vec::new(),
            dict_codes: false,
            fsst_codes: true,
            fsst_entries: map.into_iter().collect(),
        }
    }

    /// Build a Replace-mode `String` operand carrying FSST-compressed byte slices.
    pub fn fsst_replace(updates: &[(u8, Option<Vec<u8>>)]) -> Self {
        let mut p = Self::fsst_patch(updates);
        p.mode_replace = true;
        p
    }

    pub fn is_empty(&self) -> bool {
        !self.mode_replace && self.entries.is_empty() && self.fsst_entries.is_empty()
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        if self.dict_codes && self.attr_type != AttributeType::String {
            return Err(TreeError::InvalidAttribute {
                name: String::new(),
                reason: "ColumnBlockPatch dictionary codes require AttributeType::String".into(),
            });
        }
        if self.fsst_codes && self.dict_codes {
            return Err(TreeError::InvalidAttribute {
                name: String::new(),
                reason: "ColumnBlockPatch FSST and dictionary-code flags are mutually exclusive"
                    .into(),
            });
        }
        if self.fsst_codes && self.attr_type != AttributeType::String {
            return Err(TreeError::InvalidAttribute {
                name: String::new(),
                reason: "ColumnBlockPatch FSST bytes require AttributeType::String".into(),
            });
        }
        let count = if self.fsst_codes {
            self.fsst_entries.len()
        } else {
            self.entries.len()
        };
        let present_bytes = count.div_ceil(8);
        let mut values = Vec::new();
        if self.fsst_codes {
            for (_, val) in &self.fsst_entries {
                if let Some(bytes) = val {
                    values.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                    values.extend_from_slice(bytes);
                }
            }
        } else {
            for (_, val) in &self.entries {
                if let Some(v) = val {
                    if self.dict_codes {
                        encode_dict_code_value(v, &mut values)?;
                    } else {
                        encode_typed_value(self.attr_type, v, &mut values)?;
                    }
                }
            }
        }
        let mut buf = Vec::with_capacity(6 + count + present_bytes + values.len());
        buf.push(COLUMN_BLOCK_PATCH_VERSION);
        buf.push(if self.mode_replace {
            COLUMN_BLOCK_PATCH_MODE_REPLACE
        } else {
            COLUMN_BLOCK_PATCH_MODE_PATCH
        });
        buf.push(self.attr_type.as_u8());
        buf.push(if self.dict_codes {
            COLUMN_BLOCK_PATCH_FLAG_DICT_CODE
        } else if self.fsst_codes {
            COLUMN_BLOCK_PATCH_FLAG_FSST
        } else {
            0
        });
        buf.extend_from_slice(&(count as u16).to_le_bytes());
        if self.fsst_codes {
            for &(slot, _) in &self.fsst_entries {
                buf.push(slot);
            }
        } else {
            for &(slot, _) in &self.entries {
                buf.push(slot);
            }
        }
        let mut present = vec![0u8; present_bytes];
        if self.fsst_codes {
            for (i, (_, val)) in self.fsst_entries.iter().enumerate() {
                if val.is_some() {
                    present[i >> 3] |= 1 << (i & 7);
                }
            }
        } else {
            for (i, (_, val)) in self.entries.iter().enumerate() {
                if val.is_some() {
                    present[i >> 3] |= 1 << (i & 7);
                }
            }
        }
        buf.extend_from_slice(&present);
        buf.extend_from_slice(&values);
        Ok(buf)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 6 {
            return Err(TreeError::CorruptedData(
                "ColumnBlockPatch too short".into(),
            ));
        }
        if bytes[0] != COLUMN_BLOCK_PATCH_VERSION {
            return Err(TreeError::CorruptedData(format!(
                "unsupported ColumnBlockPatch version: {}",
                bytes[0]
            )));
        }
        let mode_replace = match bytes[1] {
            COLUMN_BLOCK_PATCH_MODE_PATCH => false,
            COLUMN_BLOCK_PATCH_MODE_REPLACE => true,
            other => {
                return Err(TreeError::CorruptedData(format!(
                    "unknown ColumnBlockPatch mode: {other}"
                )))
            }
        };
        let attr_type = AttributeType::from_u8(bytes[2])?;
        let flags = bytes[3];
        if flags & !(COLUMN_BLOCK_PATCH_FLAG_DICT_CODE | COLUMN_BLOCK_PATCH_FLAG_FSST) != 0 {
            return Err(TreeError::CorruptedData(format!(
                "unknown ColumnBlockPatch flags: {flags:#04x}"
            )));
        }
        let dict_codes = (flags & COLUMN_BLOCK_PATCH_FLAG_DICT_CODE) != 0;
        let fsst_codes = (flags & COLUMN_BLOCK_PATCH_FLAG_FSST) != 0;
        if dict_codes && fsst_codes {
            return Err(TreeError::CorruptedData(
                "ColumnBlockPatch FSST and dictionary-code flags are mutually exclusive".into(),
            ));
        }
        if dict_codes && attr_type != AttributeType::String {
            return Err(TreeError::CorruptedData(
                "ColumnBlockPatch dictionary code flag on non-String attr_type".into(),
            ));
        }
        if fsst_codes && attr_type != AttributeType::String {
            return Err(TreeError::CorruptedData(
                "ColumnBlockPatch FSST flag on non-String attr_type".into(),
            ));
        }
        let count = u16::from_le_bytes([bytes[4], bytes[5]]) as usize;
        if count > ROW_BLOCK_SIZE {
            return Err(TreeError::CorruptedData(
                "ColumnBlockPatch count exceeds 256".into(),
            ));
        }
        let present_bytes = count.div_ceil(8);
        let slots_end = 6 + count;
        let present_end = slots_end + present_bytes;
        if bytes.len() < present_end {
            return Err(TreeError::CorruptedData(
                "ColumnBlockPatch slots/present truncated".into(),
            ));
        }
        let mut slots: Vec<u8> = Vec::with_capacity(count);
        let mut prev: Option<u8> = None;
        for i in 0..count {
            let slot = bytes[6 + i];
            if let Some(p) = prev
                && slot <= p
            {
                return Err(TreeError::CorruptedData(
                    "ColumnBlockPatch slots not strictly ascending".into(),
                ));
            }
            prev = Some(slot);
            slots.push(slot);
        }
        let present = &bytes[slots_end..present_end];
        let mut off = present_end;
        let mut entries = Vec::with_capacity(count);
        let mut fsst_entries: Vec<(u8, Option<Vec<u8>>)> = Vec::new();
        for (i, slot) in slots.into_iter().enumerate() {
            if fsst_codes {
                if (present[i >> 3] >> (i & 7)) & 1 == 1 {
                    if off + 4 > bytes.len() {
                        return Err(TreeError::CorruptedData(
                            "ColumnBlockPatch FSST value length truncated".into(),
                        ));
                    }
                    let len = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
                    off += 4;
                    if off + len > bytes.len() {
                        return Err(TreeError::CorruptedData(
                            "ColumnBlockPatch FSST value truncated".into(),
                        ));
                    }
                    fsst_entries.push((slot, Some(bytes[off..off + len].to_vec())));
                    off += len;
                } else {
                    fsst_entries.push((slot, None));
                }
            } else if (present[i >> 3] >> (i & 7)) & 1 == 1 {
                let val = if dict_codes {
                    decode_dict_code_value(bytes, &mut off)?
                } else {
                    decode_typed_value(attr_type, bytes, &mut off)?
                };
                entries.push((slot, Some(val)));
            } else {
                entries.push((slot, None));
            }
        }
        if off != bytes.len() {
            return Err(TreeError::CorruptedData(
                "ColumnBlockPatch trailing bytes".into(),
            ));
        }
        Ok(Self {
            mode_replace,
            attr_type,
            entries,
            dict_codes,
            fsst_codes,
            fsst_entries,
        })
    }
}

fn encode_dict_code_value(val: &AttributeValue, out: &mut Vec<u8>) -> Result<()> {
    match val {
        AttributeValue::Uint(code) if *code <= u32::MAX as u64 => {
            out.extend_from_slice(&(*code as u32).to_le_bytes());
            Ok(())
        }
        other => Err(TreeError::InvalidAttribute {
            name: String::new(),
            reason: format!(
                "ColumnBlockPatch dictionary code value {other:?} must be Uint <= u32::MAX"
            ),
        }),
    }
}

fn decode_dict_code_value(bytes: &[u8], off: &mut usize) -> Result<AttributeValue> {
    if *off + 4 > bytes.len() {
        return Err(TreeError::CorruptedData(
            "ColumnBlockPatch dictionary code truncated".into(),
        ));
    }
    let code = u32::from_le_bytes(bytes[*off..*off + 4].try_into().unwrap());
    *off += 4;
    Ok(AttributeValue::Uint(code as u64))
}

fn encode_typed_value(
    attr_type: AttributeType,
    val: &AttributeValue,
    out: &mut Vec<u8>,
) -> Result<()> {
    match (attr_type, val) {
        (AttributeType::Bool, AttributeValue::Bool(b)) => out.push(u8::from(*b)),
        (AttributeType::Int, AttributeValue::Int(v)) => out.extend_from_slice(&v.to_le_bytes()),
        (AttributeType::Uint, AttributeValue::Uint(v)) => {
            out.extend_from_slice(&v.to_le_bytes())
        }
        (AttributeType::Float, AttributeValue::Float(v)) => {
            out.extend_from_slice(&v.to_le_bytes())
        }
        (AttributeType::String, AttributeValue::String(s)) => {
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        (AttributeType::IntArray, AttributeValue::IntArray(arr)) => {
            out.extend_from_slice(&(arr.len() as u32).to_le_bytes());
            for &v in arr {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        (AttributeType::UintArray, AttributeValue::UintArray(arr)) => {
            out.extend_from_slice(&(arr.len() as u32).to_le_bytes());
            for &v in arr {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        (AttributeType::StringArray, AttributeValue::StringArray(arr)) => {
            out.extend_from_slice(&(arr.len() as u32).to_le_bytes());
            for s in arr {
                out.extend_from_slice(&(s.len() as u32).to_le_bytes());
                out.extend_from_slice(s.as_bytes());
            }
        }
        _ => {
            return Err(TreeError::InvalidAttribute {
                name: String::new(),
                reason: format!(
                    "ColumnBlockPatch value {val:?} does not match declared attr_type {attr_type:?}"
                ),
            });
        }
    }
    Ok(())
}

fn need(bytes: &[u8], off: &mut usize, len: usize) -> Result<()> {
    if *off + len > bytes.len() {
        return Err(TreeError::CorruptedData(
            "ColumnBlockPatch value truncated".into(),
        ));
    }
    *off += len;
    Ok(())
}

fn decode_typed_value(attr_type: AttributeType, bytes: &[u8], off: &mut usize) -> Result<AttributeValue> {
    let take = |off: &mut usize, len: usize| -> Result<&[u8]> {
        let start = *off;
        need(bytes, off, len)?;
        Ok(&bytes[start..start + len])
    };
    match attr_type {
        AttributeType::Bool => {
            let b = take(off, 1)?;
            match b[0] {
                0 => Ok(AttributeValue::Bool(false)),
                1 => Ok(AttributeValue::Bool(true)),
                other => Err(TreeError::CorruptedData(format!(
                    "invalid bool byte in ColumnBlockPatch: {other}"
                ))),
            }
        }
        AttributeType::Int => {
            let b = take(off, 8)?;
            Ok(AttributeValue::Int(i64::from_le_bytes(b.try_into().unwrap())))
        }
        AttributeType::Uint => {
            let b = take(off, 8)?;
            Ok(AttributeValue::Uint(u64::from_le_bytes(b.try_into().unwrap())))
        }
        AttributeType::Float => {
            let b = take(off, 8)?;
            Ok(AttributeValue::Float(f64::from_le_bytes(b.try_into().unwrap())))
        }
        AttributeType::String => {
            let len = u32::from_le_bytes(take(off, 4)?.try_into().unwrap()) as usize;
            let s = take(off, len)?;
            let st = std::str::from_utf8(s)
                .map_err(|e| TreeError::CorruptedData(format!("ColumnBlockPatch utf8: {e}")))?;
            Ok(AttributeValue::String(st.to_owned()))
        }
        AttributeType::IntArray => {
            let len = u32::from_le_bytes(take(off, 4)?.try_into().unwrap()) as usize;
            let body = take(off, len.saturating_mul(8))?;
            Ok(AttributeValue::IntArray(
                body.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| i64::from_le_bytes(*c))
                    .collect(),
            ))
        }
        AttributeType::UintArray => {
            let len = u32::from_le_bytes(take(off, 4)?.try_into().unwrap()) as usize;
            let body = take(off, len.saturating_mul(8))?;
            Ok(AttributeValue::UintArray(
                body.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| u64::from_le_bytes(*c))
                    .collect(),
            ))
        }
        AttributeType::StringArray => {
            let len = u32::from_le_bytes(take(off, 4)?.try_into().unwrap()) as usize;
            let mut arr = Vec::with_capacity(len);
            for _ in 0..len {
                let slen = u32::from_le_bytes(take(off, 4)?.try_into().unwrap()) as usize;
                let s = take(off, slen)?;
                let st = std::str::from_utf8(s).map_err(|e| {
                    TreeError::CorruptedData(format!("ColumnBlockPatch utf8: {e}"))
                })?;
                arr.push(st.to_owned());
            }
            Ok(AttributeValue::StringArray(arr))
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PatchEncoding {
    Raw,
    Dict,
    Fsst,
}

impl PatchEncoding {
    #[inline]
    fn of_patch(patch: &ColumnBlockPatch) -> Self {
        if patch.dict_codes {
            Self::Dict
        } else if patch.fsst_codes {
            Self::Fsst
        } else {
            Self::Raw
        }
    }
}

/// Full merge: fold `operands` (oldest first) into `existing` (an encoded `ColumnBlock`, if
/// any), always returning a valid encoded block — possibly with `present_count == 0` when
/// every slot was cleared. Dictionary-coded operands merge without reading any dictionary blob.
pub fn merge_column_operands(existing: Option<&[u8]>, operands: &[&[u8]]) -> Result<Vec<u8>> {
    if operands.is_empty() {
        return match existing {
            Some(bytes) => Ok(bytes.to_vec()),
            None => Err(TreeError::CorruptedData(
                "column block merge with no operands and no existing value".into(),
            )),
        };
    }
    let mut patches: Vec<ColumnBlockPatch> = Vec::with_capacity(operands.len());
    for op in operands {
        patches.push(ColumnBlockPatch::decode(op)?);
    }
    let attr_type = patches[0].attr_type;
    for p in &patches {
        if p.attr_type != attr_type {
            return Err(TreeError::CorruptedData(
                "ColumnBlockPatch attr_type mismatch across operands".into(),
            ));
        }
    }
    let existing_view = match existing {
        Some(bytes) => Some(ColumnBlockView::parse(bytes)?),
        None => None,
    };
    if let Some(view) = &existing_view
        && view.attr_type != attr_type
    {
        return Err(TreeError::CorruptedData(
            "ColumnBlockPatch attr_type mismatch with existing block".into(),
        ));
    }

    let mut mode = match &existing_view {
        Some(view) => {
            if view.is_dict() {
                PatchEncoding::Dict
            } else if view.is_fsst() {
                PatchEncoding::Fsst
            } else {
                PatchEncoding::Raw
            }
        }
        None => PatchEncoding::of_patch(&patches[0]),
    };
    let mut keep_existing = existing_view.is_some();
    // None = inherit (from existing when keep_existing), Some(None) = cleared, Some(Some(v)) = set.
    let mut overlay: [Option<Option<AttributeValue>>; ROW_BLOCK_SIZE] =
        std::array::from_fn(|_| None);
    let mut overlay_fsst: [Option<Option<Vec<u8>>>; ROW_BLOCK_SIZE] =
        std::array::from_fn(|_| None);
    for patch in &patches {
        let encoding = PatchEncoding::of_patch(patch);
        if patch.mode_replace {
            mode = encoding;
            keep_existing = false;
            overlay = std::array::from_fn(|_| None);
            overlay_fsst = std::array::from_fn(|_| None);
        } else if encoding != mode {
            return Err(TreeError::CorruptedData(
                "ColumnBlockPatch encoding mismatch with existing block".into(),
            ));
        }
        if patch.fsst_codes {
            for &(slot, ref val) in &patch.fsst_entries {
                overlay_fsst[slot as usize] = Some(val.clone());
            }
        } else {
            for &(slot, ref val) in &patch.entries {
                overlay[slot as usize] = Some(val.clone());
            }
        }
    }

    match mode {
        PatchEncoding::Dict => {
            if attr_type != AttributeType::String {
                return Err(TreeError::CorruptedData(
                    "dictionary-coded ColumnBlockPatch requires String attr_type".into(),
                ));
            }
            let mut present = [0u64; 4];
            let mut present_count = 0u16;
            let mut codes = [0u32; ROW_BLOCK_SIZE];
            if keep_existing {
                let Some(view) = &existing_view else {
                    return Err(TreeError::CorruptedData(
                        "dictionary merge lost existing block".into(),
                    ));
                };
                if !view.is_dict() {
                    return Err(TreeError::CorruptedData(
                        "dictionary merge over non-dictionary existing block".into(),
                    ));
                }
                for slot_idx in 0..ROW_BLOCK_SIZE {
                    let slot = slot_idx as u8;
                    if view.is_present(slot) {
                        let code = view.get_dict_code(slot).ok_or_else(|| {
                            TreeError::CorruptedData(
                                "dictionary-encoded ColumnBlock present slot missing code".into(),
                            )
                        })?;
                        present[slot_idx >> 6] |= 1u64 << (slot_idx & 63);
                        present_count += 1;
                        codes[slot_idx] = code;
                    }
                }
            }
            for (slot_idx, entry) in overlay.iter().enumerate() {
                let word = slot_idx >> 6;
                let bit = 1u64 << (slot_idx & 63);
                match entry {
                    Some(Some(val)) => {
                        let code = match val {
                            AttributeValue::Uint(c) if *c <= u32::MAX as u64 => *c as u32,
                            other => {
                                return Err(TreeError::CorruptedData(format!(
                                    "dictionary ColumnBlockPatch value {other:?} is not a u32 code"
                                )))
                            }
                        };
                        if (present[word] & bit) == 0 {
                            present[word] |= bit;
                            present_count += 1;
                        }
                        codes[slot_idx] = code;
                    }
                    Some(None) => {
                        if (present[word] & bit) != 0 {
                            present[word] &= !bit;
                            present_count -= 1;
                        }
                        codes[slot_idx] = 0;
                    }
                    None => {}
                }
            }
            Ok(super::encode_dict_block(present, present_count, &codes))
        }
        PatchEncoding::Fsst => {
            if attr_type != AttributeType::String {
                return Err(TreeError::CorruptedData(
                    "FSST ColumnBlockPatch requires String attr_type".into(),
                ));
            }
            let mut present = [0u64; 4];
            let mut present_count = 0u16;
            let mut slots: [Option<Vec<u8>>; ROW_BLOCK_SIZE] = std::array::from_fn(|_| None);
            if keep_existing {
                let Some(view) = &existing_view else {
                    return Err(TreeError::CorruptedData("FSST merge lost existing block".into()));
                };
                if !view.is_fsst() {
                    return Err(TreeError::CorruptedData(
                        "FSST merge over non-FSST existing block".into(),
                    ));
                }
                for slot_idx in 0..ROW_BLOCK_SIZE {
                    let slot = slot_idx as u8;
                    if view.is_present(slot) {
                        let bytes = view.fsst_bytes_at(slot).ok_or_else(|| {
                            TreeError::CorruptedData(
                                "FSST-encoded ColumnBlock present slot missing bytes".into(),
                            )
                        })?;
                        present[slot_idx >> 6] |= 1u64 << (slot_idx & 63);
                        present_count += 1;
                        slots[slot_idx] = Some(bytes.to_vec());
                    }
                }
            }
            for (slot_idx, entry) in overlay_fsst.iter().enumerate() {
                let word = slot_idx >> 6;
                let bit = 1u64 << (slot_idx & 63);
                match entry {
                    Some(Some(bytes)) => {
                        if (present[word] & bit) == 0 {
                            present[word] |= bit;
                            present_count += 1;
                        }
                        slots[slot_idx] = Some(bytes.clone());
                    }
                    Some(None) => {
                        if (present[word] & bit) != 0 {
                            present[word] &= !bit;
                            present_count -= 1;
                        }
                        slots[slot_idx] = None;
                    }
                    None => {}
                }
            }
            Ok(super::encode_fsst_block(present, present_count, &slots))
        }
        PatchEncoding::Raw => {
            let mut builder = ColumnBlockBuilder::new(attr_type);
            for (slot_idx, entry) in overlay.iter().enumerate() {
                let slot = slot_idx as u8;
                match entry {
                    Some(Some(val)) => builder.set_attr_value(slot, val)?,
                    Some(None) => {}
                    None => {
                        if keep_existing
                            && let Some(view) = &existing_view
                            && view.is_present(slot)
                        {
                            let val = view.decode_attr_value_with_dict(slot, None)?;
                            builder.set_attr_value(slot, &val)?;
                        }
                    }
                }
            }
            Ok(builder.encode())
        }
    }
}

/// Partial merge: collapse `operands` (oldest first) into a single `ColumnBlockPatch`.
/// A `Replace` operand discards all prior slot updates and makes the combination a `Replace`,
/// resetting the encoding mode (raw vs dictionary-code) to match the `Replace` operand.
pub fn partial_merge_column_operands(operands: &[&[u8]]) -> Result<Vec<u8>> {
    if operands.is_empty() {
        return Err(TreeError::CorruptedData(
            "column block partial merge with no operands".into(),
        ));
    }
    let mut patches: Vec<ColumnBlockPatch> = Vec::with_capacity(operands.len());
    for op in operands {
        patches.push(ColumnBlockPatch::decode(op)?);
    }
    let attr_type = patches[0].attr_type;
    let mut mode_replace = false;
    let mut dict_codes = patches[0].dict_codes;
    let mut fsst_codes = patches[0].fsst_codes;
    let mut map: BTreeMap<u8, Option<AttributeValue>> = BTreeMap::new();
    let mut fsst_map: BTreeMap<u8, Option<Vec<u8>>> = BTreeMap::new();
    for (idx, patch) in patches.into_iter().enumerate() {
        if patch.attr_type != attr_type {
            return Err(TreeError::CorruptedData(
                "ColumnBlockPatch attr_type mismatch across operands".into(),
            ));
        }
        if idx == 0 {
            mode_replace = patch.mode_replace;
            dict_codes = patch.dict_codes;
            fsst_codes = patch.fsst_codes;
        } else if patch.mode_replace {
            map.clear();
            fsst_map.clear();
            mode_replace = true;
            dict_codes = patch.dict_codes;
            fsst_codes = patch.fsst_codes;
        } else if patch.dict_codes != dict_codes || patch.fsst_codes != fsst_codes {
            return Err(TreeError::CorruptedData(
                "ColumnBlockPatch encoding mismatch across operands".into(),
            ));
        }
        if patch.fsst_codes {
            for (slot, val) in patch.fsst_entries {
                fsst_map.insert(slot, val);
            }
        } else {
            for (slot, val) in patch.entries {
                map.insert(slot, val);
            }
        }
    }
    ColumnBlockPatch {
        mode_replace,
        attr_type,
        entries: map.into_iter().collect(),
        dict_codes,
        fsst_codes,
        fsst_entries: fsst_map.into_iter().collect(),
    }
    .encode()
}

/// Apply a single `ColumnBlockPatch` operand to an existing block blob (`None` = empty block).
pub fn apply_column_patch(existing: Option<&[u8]>, operand: &[u8]) -> Result<Vec<u8>> {
    merge_column_operands(existing, &[operand])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block_with(attr_type: AttributeType, updates: &[(u8, AttributeValue)]) -> Result<Vec<u8>> {
        let mut b = ColumnBlockBuilder::new(attr_type);
        for &(slot, ref v) in updates {
            b.set_attr_value(slot, v)?;
        }
        Ok(b.encode())
    }

    #[test]
    fn column_patch_all_types_roundtrip() {
        let cases: Vec<(AttributeType, AttributeValue)> = vec![
            (AttributeType::Bool, AttributeValue::Bool(true)),
            (AttributeType::Int, AttributeValue::Int(-42)),
            (AttributeType::Uint, AttributeValue::Uint(42)),
            (AttributeType::Float, AttributeValue::Float(1.25)),
            (AttributeType::String, AttributeValue::String("hi".into())),
            (
                AttributeType::IntArray,
                AttributeValue::IntArray(vec![1, -2]),
            ),
            (
                AttributeType::UintArray,
                AttributeValue::UintArray(vec![1, 2]),
            ),
            (
                AttributeType::StringArray,
                AttributeValue::StringArray(vec!["a".into(), "bb".into()]),
            ),
        ];
        for (ty, val) in cases {
            let patch = ColumnBlockPatch::patch(ty, &[(3, val.clone()), (9, AttributeValue::Null)]);
            let bytes = patch.encode().unwrap();
            assert_eq!(ColumnBlockPatch::decode(&bytes).unwrap(), patch);
            let merged = apply_column_patch(None, &bytes).unwrap();
            let view = ColumnBlockView::parse(&merged).unwrap();
            assert_eq!(view.present_count, 1);
            assert_eq!(view.decode_attr_value(3).unwrap(), val);
            assert!(!view.is_present(9));
        }
    }

    #[test]
    fn column_patch_empty_block_all_types() {
        let cases = [
            AttributeType::Bool,
            AttributeType::Int,
            AttributeType::Uint,
            AttributeType::Float,
            AttributeType::String,
            AttributeType::IntArray,
            AttributeType::UintArray,
            AttributeType::StringArray,
        ];
        for ty in cases {
            let base = block_with(ty, &[(0, match ty {
                AttributeType::Bool => AttributeValue::Bool(true),
                AttributeType::Int => AttributeValue::Int(1),
                AttributeType::Uint => AttributeValue::Uint(1),
                AttributeType::Float => AttributeValue::Float(1.0),
                AttributeType::String => AttributeValue::String("x".into()),
                AttributeType::IntArray => AttributeValue::IntArray(vec![1]),
                AttributeType::UintArray => AttributeValue::UintArray(vec![1]),
                AttributeType::StringArray => AttributeValue::StringArray(vec!["x".into()]),
            })]).unwrap();
            let clear = ColumnBlockPatch::patch(ty, &[(0, AttributeValue::Null)])
                .encode()
                .unwrap();
            let merged = apply_column_patch(Some(&base), &clear).unwrap();
            let view = ColumnBlockView::parse(&merged).unwrap();
            assert_eq!(view.present_count, 0, "{ty:?}");
            assert!(!view.is_present(0));
        }
    }

    #[test]
    fn column_patch_replace_and_partial() {
        let base = block_with(
            AttributeType::Int,
            &[(1, AttributeValue::Int(10)), (2, AttributeValue::Int(20))],
        )
        .unwrap();
        let p1 = ColumnBlockPatch::patch(AttributeType::Int, &[(2, AttributeValue::Int(99))])
            .encode()
            .unwrap();
        let p2 = ColumnBlockPatch::replace(AttributeType::Int, &[(5, AttributeValue::Int(50))])
            .encode()
            .unwrap();
        let merged = merge_column_operands(Some(&base), &[&p1, &p2]).unwrap();
        let view = ColumnBlockView::parse(&merged).unwrap();
        assert_eq!(view.present_count, 1);
        assert_eq!(view.decode_attr_value(5).unwrap(), AttributeValue::Int(50));

        let combined = partial_merge_column_operands(&[&p1, &p2]).unwrap();
        let patch = ColumnBlockPatch::decode(&combined).unwrap();
        assert!(patch.mode_replace);
        let via = merge_column_operands(Some(&base), &[&combined]).unwrap();
        assert_eq!(via, merged);
        // Patch-then-patch partial keeps Patch mode with last-wins.
        let p3 = ColumnBlockPatch::patch(AttributeType::Int, &[(2, AttributeValue::Int(7))])
            .encode()
            .unwrap();
        let combined2 = partial_merge_column_operands(&[&p1, &p3]).unwrap();
        let patch2 = ColumnBlockPatch::decode(&combined2).unwrap();
        assert!(!patch2.mode_replace);
        assert_eq!(patch2.entries, vec![(2, Some(AttributeValue::Int(7)))]);
    }

    #[test]
    fn column_patch_rejects_corruption() {
        assert!(ColumnBlockPatch::decode(&[]).is_err());
        let mut bad = ColumnBlockPatch::patch(AttributeType::Int, &[(1, AttributeValue::Int(1))])
            .encode()
            .unwrap();
        bad[0] = 9;
        assert!(ColumnBlockPatch::decode(&bad).is_err());
        let mut bad_flag =
            ColumnBlockPatch::dict_patch(&[(0, Some(1))]).encode().unwrap();
        bad_flag[3] = 0x80;
        assert!(ColumnBlockPatch::decode(&bad_flag).is_err());
    }

    #[test]
    fn column_patch_encode_rejects_type_mismatch() {
        // A value whose variant disagrees with the declared attr_type must fail
        // encoding instead of emitting a corrupt operand (present bit set, zero
        // value bytes) that would fail at RocksDB full-merge time.
        let mismatched = ColumnBlockPatch::patch(
            AttributeType::Int,
            &[(1, AttributeValue::String("oops".into()))],
        );
        assert!(matches!(
            mismatched.encode(),
            Err(TreeError::InvalidAttribute { .. })
        ));
        let mismatched_direct = ColumnBlockPatch {
            mode_replace: false,
            attr_type: AttributeType::String,
            entries: vec![(0, Some(AttributeValue::Int(7)))],
            dict_codes: false,
            fsst_codes: false,
            fsst_entries: Vec::new(),
        };
        assert!(mismatched_direct.encode().is_err());
        // Some(Null) is not a typed value; clears use None entries.
        let null_value = ColumnBlockPatch {
            mode_replace: false,
            attr_type: AttributeType::Int,
            entries: vec![(0, Some(AttributeValue::Null))],
            dict_codes: false,
            fsst_codes: false,
            fsst_entries: Vec::new(),
        };
        assert!(null_value.encode().is_err());
    }

    #[test]
    fn column_patch_dictionary_codes_merge_and_replace() {
        let p1 = ColumnBlockPatch::dict_patch(&[(1, Some(5)), (3, Some(70_000)), (4, None)]);
        let p1_bytes = p1.encode().unwrap();
        assert_eq!(ColumnBlockPatch::decode(&p1_bytes).unwrap(), p1);

        let dict_block = merge_column_operands(None, &[&p1_bytes]).unwrap();
        let view = ColumnBlockView::parse(&dict_block).unwrap();
        assert!(view.is_dict());
        assert_eq!(view.present_count, 2);
        assert_eq!(view.width, 4);
        assert_eq!(view.get_dict_code(1), Some(5));
        assert_eq!(view.get_dict_code(3), Some(70_000));

        let p2 = ColumnBlockPatch::dict_patch(&[(1, None), (2, Some(7))]);
        let p2_bytes = p2.encode().unwrap();
        let merged = merge_column_operands(Some(&dict_block), &[&p2_bytes]).unwrap();
        let v2 = ColumnBlockView::parse(&merged).unwrap();
        assert!(v2.is_dict());
        assert_eq!(v2.present_count, 2);
        assert_eq!(v2.get_dict_code(1), None);
        assert_eq!(v2.get_dict_code(2), Some(7));
        assert_eq!(v2.get_dict_code(3), Some(70_000));

        let clear = ColumnBlockPatch::dict_patch(&[(2, None), (3, None)])
            .encode()
            .unwrap();
        let empty = merge_column_operands(Some(&merged), &[&clear]).unwrap();
        let ev = ColumnBlockView::parse(&empty).unwrap();
        assert!(ev.is_dict());
        assert_eq!(ev.present_count, 0);
        assert_eq!(ev.width, 0);

        // Replace switches encodings cleanly in both directions.
        let raw_base = block_with(
            AttributeType::String,
            &[(1, AttributeValue::String("x".into()))],
        )
        .unwrap();
        let dict_replace = ColumnBlockPatch::dict_replace(&[(2, Some(9))])
            .encode()
            .unwrap();
        let to_dict = merge_column_operands(Some(&raw_base), &[&dict_replace]).unwrap();
        let dv = ColumnBlockView::parse(&to_dict).unwrap();
        assert!(dv.is_dict());
        assert_eq!(dv.present_count, 1);
        assert_eq!(dv.get_dict_code(2), Some(9));
        assert!(!dv.is_present(1));

        let raw_replace = ColumnBlockPatch::replace(
            AttributeType::String,
            &[(3, AttributeValue::String("y".into()))],
        )
        .encode()
        .unwrap();
        let to_raw = merge_column_operands(Some(&to_dict), &[&raw_replace]).unwrap();
        let rv = ColumnBlockView::parse(&to_raw).unwrap();
        assert!(!rv.is_dict());
        assert_eq!(rv.present_count, 1);
        assert_eq!(
            rv.decode_attr_value(3).unwrap(),
            AttributeValue::String("y".into())
        );

        // Partial merge preserves dictionary encoding and rejects mixed non-Replace encodings.
        let combined = partial_merge_column_operands(&[&p1_bytes, &p2_bytes]).unwrap();
        let cp = ColumnBlockPatch::decode(&combined).unwrap();
        assert!(cp.dict_codes);
        assert!(!cp.mode_replace);
        let via = merge_column_operands(Some(&dict_block), &[&combined]).unwrap();
        assert_eq!(via, merged);

        let raw_patch = ColumnBlockPatch::patch(
            AttributeType::String,
            &[(1, AttributeValue::String("z".into()))],
        )
        .encode()
        .unwrap();
        assert!(merge_column_operands(Some(&dict_block), &[&raw_patch]).is_err());
        assert!(merge_column_operands(Some(&raw_base), &[&p1_bytes]).is_err());
        assert!(partial_merge_column_operands(&[&dict_block, &raw_patch]).is_err());
        assert!(partial_merge_column_operands(&[&p1_bytes, &raw_patch]).is_err());

        let reset = partial_merge_column_operands(&[&raw_patch, &dict_replace]).unwrap();
        let rp = ColumnBlockPatch::decode(&reset).unwrap();
        assert!(rp.dict_codes && rp.mode_replace);
        let via = merge_column_operands(Some(&raw_base), &[&reset]).unwrap();
        assert_eq!(via, to_dict);
    }

    #[test]
    fn column_patch_fsst_merge_replace_and_mismatch() {
        // Compressed bytes are opaque to the merge operator (not valid UTF-8 in general).
        let p1 = ColumnBlockPatch::fsst_patch(&[
            (1, Some(vec![1, 2, 3])),
            (3, Some(vec![9, 9, 9, 9])),
            (4, None),
        ]);
        let p1_bytes = p1.encode().unwrap();
        assert_eq!(ColumnBlockPatch::decode(&p1_bytes).unwrap(), p1);
        assert!(!p1.is_empty());
        assert!(ColumnBlockPatch::fsst_patch(&[]).is_empty());

        let fsst_block = merge_column_operands(None, &[&p1_bytes]).unwrap();
        let view = ColumnBlockView::parse(&fsst_block).unwrap();
        assert!(view.is_fsst());
        assert!(!view.is_dict());
        assert_eq!(view.present_count, 2);
        assert_eq!(view.fsst_bytes_at(1), Some(vec![1, 2, 3].as_slice()));
        assert_eq!(view.fsst_bytes_at(3), Some(vec![9, 9, 9, 9].as_slice()));
        assert_eq!(view.fsst_bytes_at(4), None);

        let p2 = ColumnBlockPatch::fsst_patch(&[(1, None), (2, Some(vec![7]))]);
        let p2_bytes = p2.encode().unwrap();
        let merged = merge_column_operands(Some(&fsst_block), &[&p2_bytes]).unwrap();
        let v2 = ColumnBlockView::parse(&merged).unwrap();
        assert!(v2.is_fsst());
        assert_eq!(v2.present_count, 2);
        assert_eq!(v2.fsst_bytes_at(1), None);
        assert_eq!(v2.fsst_bytes_at(2), Some(vec![7].as_slice()));
        assert_eq!(v2.fsst_bytes_at(3), Some(vec![9, 9, 9, 9].as_slice()));

        // Clearing every slot yields a valid empty FSST block.
        let clear = ColumnBlockPatch::fsst_patch(&[(2, None), (3, None)])
            .encode()
            .unwrap();
        let empty = merge_column_operands(Some(&merged), &[&clear]).unwrap();
        let ev = ColumnBlockView::parse(&empty).unwrap();
        assert!(ev.is_fsst());
        assert_eq!(ev.present_count, 0);

        // Partial merge preserves FSST encoding; encoding transitions need Replace.
        let combined = partial_merge_column_operands(&[&p1_bytes, &p2_bytes]).unwrap();
        let cp = ColumnBlockPatch::decode(&combined).unwrap();
        assert!(cp.fsst_codes && !cp.mode_replace);
        let via = merge_column_operands(Some(&fsst_block), &[&combined]).unwrap();
        assert_eq!(via, merged);

        let raw_base = block_with(
            AttributeType::String,
            &[(1, AttributeValue::String("x".into()))],
        )
        .unwrap();
        let raw_patch = ColumnBlockPatch::patch(
            AttributeType::String,
            &[(1, AttributeValue::String("z".into()))],
        )
        .encode()
        .unwrap();
        assert!(merge_column_operands(Some(&fsst_block), &[&raw_patch]).is_err());
        assert!(merge_column_operands(Some(&raw_base), &[&p1_bytes]).is_err());
        assert!(partial_merge_column_operands(&[&p1_bytes, &raw_patch]).is_err());

        // Replace switches FSST <-> raw cleanly in both directions.
        let fsst_replace = ColumnBlockPatch::fsst_replace(&[(5, Some(vec![5, 5]))])
            .encode()
            .unwrap();
        let to_fsst = merge_column_operands(Some(&raw_base), &[&fsst_replace]).unwrap();
        let fv = ColumnBlockView::parse(&to_fsst).unwrap();
        assert!(fv.is_fsst());
        assert_eq!(fv.present_count, 1);
        assert_eq!(fv.fsst_bytes_at(5), Some(vec![5, 5].as_slice()));

        let raw_replace = ColumnBlockPatch::replace(
            AttributeType::String,
            &[(6, AttributeValue::String("y".into()))],
        )
        .encode()
        .unwrap();
        let to_raw = merge_column_operands(Some(&fsst_block), &[&raw_replace]).unwrap();
        let rv = ColumnBlockView::parse(&to_raw).unwrap();
        assert!(!rv.is_fsst());
        assert_eq!(
            rv.decode_attr_value(6).unwrap(),
            AttributeValue::String("y".into())
        );
    }
}
