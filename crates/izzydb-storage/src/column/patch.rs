//! `ColumnBlockPatch` merge operand for `cf_columns`.
//!
//! A patch overlays up to 256 slot updates onto one encoded `ColumnBlock`, so a bulk column
//! import or a point update can change a few slots without a read-modify-write of the block.
//!
//! ```text
//! [version: u8 = 0x01]
//! [mode: u8]          // 0 = Patch (overlay listed slots), 1 = Replace (unlisted slots become Null)
//! [attr_type: u8]     // AttributeType::as_u8()
//! [reserved: u8 = 0]
//! [count: u16 LE]     // slot updates, strictly ascending slots
//! [slots: count × u8]
//! [present_bits: ceil(count / 8) bytes]   // bit i = 1 -> value follows; 0 -> clear to Null
//! [values...]         // compact typed values for present entries, in slot order
//!                     //   Bool 1 B | Int/Uint/Float 8 B LE | String [len u32][utf8]
//!                     //   IntArray/UintArray [len u32][len × 8 B] | StringArray [len u32]([slen u32][utf8])…
//! ```

use izzydb_core::config::ROW_BLOCK_SIZE;
use izzydb_core::error::{Result, TreeError};
use izzydb_core::schema::{AttributeType, AttributeValue};

use super::*;

/// Binary version byte of the `ColumnBlockPatch` operand format.
pub const COLUMN_PATCH_VERSION: u8 = 0x01;

/// How a [`ColumnBlockPatch`] treats slots it does not list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ColumnPatchMode {
    /// Overlay only the listed slots; other slots keep their value.
    Patch = 0,
    /// Replace the whole block: unlisted slots become `Null`.
    Replace = 1,
}

/// Decoded `ColumnBlockPatch` operand.
///
/// ```text
/// ColumnBlockPatch { mode: Patch, attr_type: Int, updates: [(3, Some(Int(9))), (4, None)] }
/// // slot 3 := 9, slot 4 := Null, every other slot unchanged
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnBlockPatch {
    /// Whether unlisted slots keep their value or become `Null`.
    pub mode: ColumnPatchMode,
    /// Column type; must match the stored block and every other operand on the key.
    pub attr_type: AttributeType,
    /// Slot updates, strictly ascending by slot; `None` clears the slot.
    pub updates: Vec<(u8, Option<AttributeValue>)>,
}

impl ColumnBlockPatch {
    /// Create an empty patch.
    pub fn new(mode: ColumnPatchMode, attr_type: AttributeType) -> Self {
        Self {
            mode,
            attr_type,
            updates: Vec::new(),
        }
    }

    /// Record `slot := val` (`Null` clears). Slots may be recorded in any order; a later call for
    /// the same slot wins.
    pub fn set(&mut self, slot: u8, val: AttributeValue) {
        let val = (!matches!(val, AttributeValue::Null)).then_some(val);
        match self.updates.binary_search_by_key(&slot, |u| u.0) {
            Ok(i) => self.updates[i].1 = val,
            Err(i) => self.updates.insert(i, (slot, val)),
        }
    }

    /// Encode the operand.
    pub fn encode(&self) -> Vec<u8> {
        let count = self.updates.len();
        let mut buf = Vec::with_capacity(6 + count * 10);
        buf.push(COLUMN_PATCH_VERSION);
        buf.push(self.mode as u8);
        buf.push(self.attr_type.as_u8());
        buf.push(0);
        buf.extend_from_slice(&(count as u16).to_le_bytes());
        for (slot, _) in &self.updates {
            buf.push(*slot);
        }
        let bits_at = buf.len();
        buf.resize(bits_at + count.div_ceil(8), 0);
        for (i, (_, val)) in self.updates.iter().enumerate() {
            if let Some(v) = val {
                buf[bits_at + i / 8] |= 1 << (i % 8);
                push_value(&mut buf, v);
            }
        }
        buf
    }

    /// Decode an operand.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let err = |m: &str| TreeError::CorruptedData(format!("cf_columns patch: {m}"));
        if bytes.len() < 6 {
            return Err(err("header truncated"));
        }
        if bytes[0] != COLUMN_PATCH_VERSION {
            return Err(err("unsupported version"));
        }
        let mode = match bytes[1] {
            0 => ColumnPatchMode::Patch,
            1 => ColumnPatchMode::Replace,
            _ => return Err(err("unknown mode")),
        };
        let attr_type = AttributeType::from_u8(bytes[2])?;
        let count = u16::from_le_bytes([bytes[4], bytes[5]]) as usize;
        if count > ROW_BLOCK_SIZE {
            return Err(err("too many slots"));
        }
        let slots_end = 6 + count;
        let bits_end = slots_end + count.div_ceil(8);
        if bytes.len() < bits_end {
            return Err(err("slot table truncated"));
        }
        let slots = &bytes[6..slots_end];
        let bits = &bytes[slots_end..bits_end];
        let mut off = bits_end;
        let mut updates = Vec::with_capacity(count);
        let mut prev: Option<u8> = None;
        for (i, &slot) in slots.iter().enumerate() {
            if prev.is_some_and(|p| p >= slot) {
                return Err(err("slots not strictly ascending"));
            }
            prev = Some(slot);
            if bits[i / 8] & (1 << (i % 8)) != 0 {
                let v = read_value(attr_type, bytes, &mut off).ok_or_else(|| err("value truncated"))?;
                updates.push((slot, Some(v)));
            } else {
                updates.push((slot, None));
            }
        }
        if off != bytes.len() {
            return Err(err("trailing bytes"));
        }
        Ok(Self {
            mode,
            attr_type,
            updates,
        })
    }
}

fn push_value(buf: &mut Vec<u8>, v: &AttributeValue) {
    match v {
        AttributeValue::Null => {}
        AttributeValue::Bool(b) => buf.push(*b as u8),
        AttributeValue::Int(x) => buf.extend_from_slice(&x.to_le_bytes()),
        AttributeValue::Uint(x) => buf.extend_from_slice(&x.to_le_bytes()),
        AttributeValue::Float(x) => buf.extend_from_slice(&x.to_le_bytes()),
        AttributeValue::String(s) => {
            buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }
        AttributeValue::IntArray(a) => {
            buf.extend_from_slice(&(a.len() as u32).to_le_bytes());
            for x in a {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        AttributeValue::UintArray(a) => {
            buf.extend_from_slice(&(a.len() as u32).to_le_bytes());
            for x in a {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        AttributeValue::StringArray(a) => {
            buf.extend_from_slice(&(a.len() as u32).to_le_bytes());
            for s in a {
                buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
                buf.extend_from_slice(s.as_bytes());
            }
        }
    }
}

fn take<'a>(bytes: &'a [u8], off: &mut usize, n: usize) -> Option<&'a [u8]> {
    let end = off.checked_add(n)?;
    let s = bytes.get(*off..end)?;
    *off = end;
    Some(s)
}

fn take_u32(bytes: &[u8], off: &mut usize) -> Option<u32> {
    Some(u32::from_le_bytes(take(bytes, off, 4)?.try_into().ok()?))
}

fn take_u64(bytes: &[u8], off: &mut usize) -> Option<[u8; 8]> {
    take(bytes, off, 8)?.try_into().ok()
}

fn read_value(ty: AttributeType, bytes: &[u8], off: &mut usize) -> Option<AttributeValue> {
    Some(match ty {
        AttributeType::Bool => AttributeValue::Bool(take(bytes, off, 1)?[0] != 0),
        AttributeType::Int => AttributeValue::Int(i64::from_le_bytes(take_u64(bytes, off)?)),
        AttributeType::Uint => AttributeValue::Uint(u64::from_le_bytes(take_u64(bytes, off)?)),
        AttributeType::Float => AttributeValue::Float(f64::from_le_bytes(take_u64(bytes, off)?)),
        AttributeType::String => {
            let n = take_u32(bytes, off)? as usize;
            AttributeValue::String(String::from_utf8(take(bytes, off, n)?.to_vec()).ok()?)
        }
        AttributeType::IntArray => {
            let n = take_u32(bytes, off)? as usize;
            let mut v = Vec::with_capacity(n.min(1 << 16));
            for _ in 0..n {
                v.push(i64::from_le_bytes(take_u64(bytes, off)?));
            }
            AttributeValue::IntArray(v)
        }
        AttributeType::UintArray => {
            let n = take_u32(bytes, off)? as usize;
            let mut v = Vec::with_capacity(n.min(1 << 16));
            for _ in 0..n {
                v.push(u64::from_le_bytes(take_u64(bytes, off)?));
            }
            AttributeValue::UintArray(v)
        }
        AttributeType::StringArray => {
            let n = take_u32(bytes, off)? as usize;
            let mut v = Vec::with_capacity(n.min(1 << 16));
            for _ in 0..n {
                let l = take_u32(bytes, off)? as usize;
                v.push(String::from_utf8(take(bytes, off, l)?.to_vec()).ok()?);
            }
            AttributeValue::StringArray(v)
        }
    })
}

/// Apply `operands` (oldest first) to the base block `existing` and return an encoded
/// `ColumnBlock`.
///
/// RocksDB's `FullMerge` cannot delete a key, so a block whose slots were all cleared is encoded
/// as a valid block with `present_count == 0` (equivalent to an absent key for every reader).
pub fn full_merge_column_blocks<'a>(
    existing: Option<&[u8]>,
    operands: impl IntoIterator<Item = &'a [u8]>,
) -> Result<Vec<u8>> {
    let base = existing.map(ColumnBlockView::parse).transpose()?;
    let mut attr_type = base.as_ref().map(|v| v.attr_type);
    // None = inherit from the base block; Some(None) = cleared; Some(Some(v)) = set.
    let mut overlay: Vec<Option<Option<AttributeValue>>> = vec![None; ROW_BLOCK_SIZE];
    for op in operands {
        let patch = ColumnBlockPatch::decode(op)?;
        match attr_type {
            Some(t) if t != patch.attr_type => {
                return Err(TreeError::CorruptedData(
                    "cf_columns patch attr_type mismatch".into(),
                ));
            }
            _ => attr_type = Some(patch.attr_type),
        }
        if patch.mode == ColumnPatchMode::Replace {
            overlay.iter_mut().for_each(|s| *s = Some(None));
        }
        for (slot, val) in patch.updates {
            overlay[slot as usize] = Some(val);
        }
    }
    let attr_type = attr_type
        .ok_or_else(|| TreeError::CorruptedData("cf_columns merge without type".into()))?;
    let mut builder = ColumnBlockBuilder::new(attr_type);
    for (slot_idx, state) in overlay.into_iter().enumerate() {
        let slot = slot_idx as u8;
        match state {
            Some(Some(v)) => builder.set_attr_value(slot, &v)?,
            Some(None) => {}
            None => {
                if let Some(view) = base.as_ref()
                    && view.is_present(slot)
                {
                    builder.set_attr_value(slot, &view.decode_attr_value(slot)?)?;
                }
            }
        }
    }
    Ok(builder.encode())
}

/// Combine `operands` (oldest first) into one `ColumnBlockPatch`; a `Replace` operand discards
/// everything before it and makes the combined patch a `Replace`.
pub fn partial_merge_column_blocks<'a>(
    operands: impl IntoIterator<Item = &'a [u8]>,
) -> Result<Vec<u8>> {
    let mut combined: Option<ColumnBlockPatch> = None;
    for op in operands {
        let patch = ColumnBlockPatch::decode(op)?;
        match combined.as_mut() {
            None => combined = Some(patch),
            Some(acc) => {
                if acc.attr_type != patch.attr_type {
                    return Err(TreeError::CorruptedData(
                        "cf_columns patch attr_type mismatch".into(),
                    ));
                }
                if patch.mode == ColumnPatchMode::Replace {
                    *acc = patch;
                } else {
                    for (slot, val) in patch.updates {
                        match acc.updates.binary_search_by_key(&slot, |u| u.0) {
                            Ok(i) => acc.updates[i].1 = val,
                            Err(i) => acc.updates.insert(i, (slot, val)),
                        }
                    }
                }
            }
        }
    }
    let combined =
        combined.ok_or_else(|| TreeError::CorruptedData("cf_columns partial merge empty".into()))?;
    Ok(combined.encode())
}
