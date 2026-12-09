//! `ColumnBlockPatch` merge operands for `cf_columns`.
//!
//! Binary format (v1):
//! ```text
//! [version: u8 = 0x01]
//! [mode: u8]          // 0 = Patch (overlay listed slots), 1 = Replace (unlisted slots -> Null)
//! [attr_type: u8]     // AttributeType::as_u8()
//! [reserved: u8 = 0]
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
        }
    }

    /// Build a Replace-mode operand from `(slot, value)` updates (`Null` clears the slot;
    /// unlisted slots are also cleared at full-merge time).
    pub fn replace(attr_type: AttributeType, updates: &[(u8, AttributeValue)]) -> Self {
        let mut p = Self::patch(attr_type, updates);
        p.mode_replace = true;
        p
    }

    pub fn is_empty(&self) -> bool {
        !self.mode_replace && self.entries.is_empty()
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        let count = self.entries.len();
        let present_bytes = count.div_ceil(8);
        let mut values = Vec::new();
        for (_, val) in &self.entries {
            if let Some(v) = val {
                encode_typed_value(self.attr_type, v, &mut values)?;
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
        buf.push(0);
        buf.extend_from_slice(&(count as u16).to_le_bytes());
        for &(slot, _) in &self.entries {
            buf.push(slot);
        }
        let mut present = vec![0u8; present_bytes];
        for (i, (_, val)) in self.entries.iter().enumerate() {
            if val.is_some() {
                present[i >> 3] |= 1 << (i & 7);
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
        if bytes[3] != 0 {
            return Err(TreeError::CorruptedData(
                "ColumnBlockPatch reserved byte non-zero".into(),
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
        for (i, slot) in slots.into_iter().enumerate() {
            if (present[i >> 3] >> (i & 7)) & 1 == 1 {
                let val = decode_typed_value(attr_type, bytes, &mut off)?;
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
        })
    }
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

/// Full merge: fold `operands` (oldest first) into `existing` (an encoded `ColumnBlock`, if
/// any), always returning a valid encoded block — possibly with `present_count == 0` when
/// every slot was cleared.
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

    // None = inherit, Some(None) = cleared, Some(Some(v)) = set.
    let mut overlay: [Option<Option<AttributeValue>>; ROW_BLOCK_SIZE] =
        std::array::from_fn(|_| None);
    for patch in &patches {
        if patch.mode_replace {
            overlay = std::array::from_fn(|_| Some(None));
        }
        for &(slot, ref val) in &patch.entries {
            overlay[slot as usize] = Some(val.clone());
        }
    }

    let mut builder = ColumnBlockBuilder::new(attr_type);
    for (slot, entry) in overlay.iter().enumerate() {
        match entry {
            Some(Some(val)) => builder.set_attr_value(slot as u8, val)?,
            Some(None) => {}
            None => {
                if let Some(view) = &existing_view
                    && view.is_present(slot as u8)
                {
                    let val = view.decode_attr_value(slot as u8)?;
                    builder.set_attr_value(slot as u8, &val)?;
                }
            }
        }
    }
    Ok(builder.encode())
}

/// Partial merge: collapse `operands` (oldest first) into a single `ColumnBlockPatch`.
/// A `Replace` operand discards all prior slot updates and makes the combination a `Replace`.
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
    let mut map: BTreeMap<u8, Option<AttributeValue>> = BTreeMap::new();
    for patch in patches {
        if patch.attr_type != attr_type {
            return Err(TreeError::CorruptedData(
                "ColumnBlockPatch attr_type mismatch across operands".into(),
            ));
        }
        if patch.mode_replace {
            map.clear();
            mode_replace = true;
        }
        for (slot, val) in patch.entries {
            map.insert(slot, val);
        }
    }
    ColumnBlockPatch {
        mode_replace,
        attr_type,
        entries: map.into_iter().collect(),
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
        };
        assert!(mismatched_direct.encode().is_err());
        // Some(Null) is not a typed value; clears use None entries.
        let null_value = ColumnBlockPatch {
            mode_replace: false,
            attr_type: AttributeType::Int,
            entries: vec![(0, Some(AttributeValue::Null))],
        };
        assert!(null_value.encode().is_err());
    }
}
