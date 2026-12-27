//! `RowPatch` merge operands for `cf_records 0x01`.
//!
//! Binary format (v1):
//! ```text
//! [version: u8 = 0x01]
//! [count: u16 LE]
//! [dir: count * 8 bytes, strictly sorted by attr_id ascending]:
//!   [attr_id: u16 LE][kind: u8][reserved: u8 = 0][offset: u32 LE]
//! [payloads...]  // per-kind encoding identical to `RowView` v3 payloads
//! ```
//!
//! `kind == ROW_VAL_NULL` (0) means "remove/clear the attribute".

use std::collections::BTreeMap;

use izzydb_core::config::AttrId;
use izzydb_core::error::{Result, TreeError};
use izzydb_core::schema::AttributeValue;

use super::super::*;
use super::view::RowView;

pub const ROW_PATCH_VERSION: u8 = 0x01;
const ROW_PATCH_HEADER_LEN: usize = 3;
const ROW_PATCH_DIR_ENTRY_LEN: usize = 8;

/// Encode `entries` as a single `RowPatch` operand (sorted by `AttrId`, last wins per id).
///
/// ```text
/// let patch = encode_row_patch(&[(3, AttributeValue::Int(7))]).unwrap();
/// ```
pub fn encode_row_patch(entries: &[(AttrId, AttributeValue)]) -> Result<Vec<u8>> {
    let mut collapsed: BTreeMap<AttrId, (u8, Vec<u8>)> = BTreeMap::new();
    for &(attr_id, ref val) in entries {
        let (kind, payload) = encode_payload(val)?;
        collapsed.insert(attr_id, (kind, payload));
    }
    encode_collapsed_patch_owned(&collapsed)
}

fn encode_collapsed_patch_owned_refs(
    collapsed: &BTreeMap<AttrId, (u8, &[u8])>,
) -> Vec<u8> {
    let count = collapsed.len();
    let dir_end = ROW_PATCH_HEADER_LEN + count * ROW_PATCH_DIR_ENTRY_LEN;
    let payload_len: usize = collapsed.values().map(|(_, p)| p.len()).sum();
    let mut buf = Vec::with_capacity(dir_end + payload_len);
    buf.push(ROW_PATCH_VERSION);
    buf.extend_from_slice(&(count as u16).to_le_bytes());
    buf.resize(dir_end, 0);
    for (idx, (&attr_id, &(kind, payload))) in collapsed.iter().enumerate() {
        let offset = buf.len() as u32;
        let off = ROW_PATCH_HEADER_LEN + idx * ROW_PATCH_DIR_ENTRY_LEN;
        buf[off..off + 2].copy_from_slice(&attr_id.to_le_bytes());
        buf[off + 2] = kind;
        buf[off + 3] = 0;
        buf[off + 4..off + 8].copy_from_slice(&offset.to_le_bytes());
        buf.extend_from_slice(payload);
    }
    buf
}

fn encode_collapsed_patch_owned(collapsed: &BTreeMap<AttrId, (u8, Vec<u8>)>) -> Result<Vec<u8>> {
    let refs: BTreeMap<AttrId, (u8, &[u8])> = collapsed
        .iter()
        .map(|(&id, &(kind, ref p))| (id, (kind, p.as_slice())))
        .collect();
    Ok(encode_collapsed_patch_owned_refs(&refs))
}

/// Encode one attribute value into its `RowView` v3 payload, returning `(kind, payload)`.
pub(crate) fn encode_payload(val: &AttributeValue) -> Result<(u8, Vec<u8>)> {
    let mut buf = Vec::new();
    let kind = match val {
        AttributeValue::Null => ROW_VAL_NULL,
        AttributeValue::Bool(b) => {
            buf.push(u8::from(*b));
            ROW_VAL_BOOL
        }
        AttributeValue::Int(v) => {
            buf.extend_from_slice(&v.to_le_bytes());
            ROW_VAL_INT
        }
        AttributeValue::Uint(v) => {
            buf.extend_from_slice(&v.to_le_bytes());
            ROW_VAL_UINT
        }
        AttributeValue::Float(v) => {
            if v.is_nan() {
                return Err(TreeError::InvalidAttribute {
                    name: String::new(),
                    reason: "NaN float attribute values are not allowed".into(),
                });
            }
            buf.extend_from_slice(&v.to_le_bytes());
            ROW_VAL_FLOAT
        }
        AttributeValue::String(s) => {
            buf.extend_from_slice(s.as_bytes());
            ROW_VAL_STRING
        }
        AttributeValue::StringArray(arr) => {
            buf.extend_from_slice(&(arr.len() as u32).to_le_bytes());
            for s in arr {
                buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
                buf.extend_from_slice(s.as_bytes());
            }
            ROW_VAL_STRING_ARRAY
        }
        AttributeValue::IntArray(arr) => {
            buf.extend_from_slice(&(arr.len() as u32).to_le_bytes());
            for &v in arr {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            ROW_VAL_INT_ARRAY
        }
        AttributeValue::UintArray(arr) => {
            buf.extend_from_slice(&(arr.len() as u32).to_le_bytes());
            for &v in arr {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            ROW_VAL_UINT_ARRAY
        }
    };
    Ok((kind, buf))
}

/// Borrowed decode of one `RowPatch` operand: `(attr_id, kind, payload)` triples, sorted.
pub fn decode_row_patch(bytes: &[u8]) -> Result<Vec<(AttrId, u8, &[u8])>> {
    if bytes.len() < ROW_PATCH_HEADER_LEN {
        return Err(TreeError::CorruptedData("RowPatch too short".into()));
    }
    if bytes[0] != ROW_PATCH_VERSION {
        return Err(TreeError::CorruptedData(format!(
            "unsupported RowPatch version: {}",
            bytes[0]
        )));
    }
    let count = u16::from_le_bytes([bytes[1], bytes[2]]) as usize;
    let dir_end = ROW_PATCH_HEADER_LEN + count * ROW_PATCH_DIR_ENTRY_LEN;
    if bytes.len() < dir_end {
        return Err(TreeError::CorruptedData("RowPatch directory truncated".into()));
    }
    let mut out = Vec::with_capacity(count);
    let mut prev: Option<AttrId> = None;
    for idx in 0..count {
        let off = ROW_PATCH_HEADER_LEN + idx * ROW_PATCH_DIR_ENTRY_LEN;
        let attr_id = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
        let kind = bytes[off + 2];
        if bytes[off + 3] != 0 {
            return Err(TreeError::CorruptedData(
                "RowPatch reserved dir byte non-zero".into(),
            ));
        }
        if let Some(p) = prev
            && attr_id <= p
        {
            return Err(TreeError::CorruptedData(
                "RowPatch directory not strictly ascending".into(),
            ));
        }
        prev = Some(attr_id);
        let start = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize;
        let end = if idx + 1 < count {
            let noff = ROW_PATCH_HEADER_LEN + (idx + 1) * ROW_PATCH_DIR_ENTRY_LEN;
            u32::from_le_bytes(bytes[noff + 4..noff + 8].try_into().unwrap()) as usize
        } else {
            bytes.len()
        };
        if start < dir_end || start > end || end > bytes.len() {
            return Err(TreeError::CorruptedData(
                "RowPatch payload offset out of bounds".into(),
            ));
        }
        if kind == ROW_VAL_NULL && start != end {
            return Err(TreeError::CorruptedData(
                "RowPatch NULL payload must be empty".into(),
            ));
        }
        out.push((attr_id, kind, &bytes[start..end]));
    }
    Ok(out)
}

fn collapse_operands<'a>(
    operands: &[&'a [u8]],
) -> Result<BTreeMap<AttrId, (u8, &'a [u8])>> {
    let mut collapsed: BTreeMap<AttrId, (u8, &[u8])> = BTreeMap::new();
    for op in operands {
        for (attr_id, kind, payload) in decode_row_patch(op)? {
            collapsed.insert(attr_id, (kind, payload));
        }
    }
    Ok(collapsed)
}

/// Full merge: fold `operands` (oldest first) into `existing` (a `RowView` v3 blob, if any),
/// producing a fresh `RowView` v3 blob. `ROW_VAL_NULL` patch entries remove the attribute.
pub fn merge_row_operands(existing: Option<&[u8]>, operands: &[&[u8]]) -> Result<Vec<u8>> {
    let collapsed = collapse_operands(operands)?;
    let mut flags: u8 = 0;
    let mut merged: BTreeMap<AttrId, (u8, &[u8])> = BTreeMap::new();
    if let Some(bytes) = existing {
        let view = RowView::parse(bytes)?;
        if view.has_vector() {
            flags |= ROW_FLAG_HAS_VECTOR;
        }
        for idx in 0..view.len() {
            let (attr_id, kind, start, end) = view.dir_entry(idx);
            if end < start || end > bytes.len() {
                return Err(TreeError::CorruptedData(
                    "cf_records 0x01 directory offset out of bounds".into(),
                ));
            }
            merged.insert(attr_id, (kind, &bytes[start..end]));
        }
    }
    for (attr_id, (kind, payload)) in collapsed {
        if kind == ROW_VAL_NULL {
            merged.remove(&attr_id);
        } else {
            merged.insert(attr_id, (kind, payload));
        }
    }
    Ok(encode_row_view(flags, &merged))
}

fn encode_row_view(flags: u8, entries: &BTreeMap<AttrId, (u8, &[u8])>) -> Vec<u8> {
    let count = entries.len();
    let dir_end = ROW_HEADER_LEN + count * ROW_DIR_ENTRY_LEN;
    let payload_len: usize = entries.values().map(|(_, p)| p.len()).sum();
    let mut buf = Vec::with_capacity(dir_end + payload_len);
    buf.push(ROW_FORMAT_V3);
    buf.push(flags);
    buf.extend_from_slice(&(count as u16).to_le_bytes());
    buf.resize(dir_end, 0);
    for (idx, (&attr_id, &(kind, payload))) in entries.iter().enumerate() {
        let offset = buf.len() as u32;
        let off = ROW_HEADER_LEN + idx * ROW_DIR_ENTRY_LEN;
        buf[off..off + 2].copy_from_slice(&attr_id.to_le_bytes());
        buf[off + 2] = kind;
        buf[off + 3] = 0;
        buf[off + 4..off + 8].copy_from_slice(&offset.to_le_bytes());
        buf.extend_from_slice(payload);
    }
    buf
}

/// Partial merge: combine `operands` (oldest first) into one `RowPatch`, preserving
/// `ROW_VAL_NULL` entries so a later full merge still clears those attributes.
pub fn partial_merge_row_operands(operands: &[&[u8]]) -> Result<Vec<u8>> {
    let collapsed = collapse_operands(operands)?;
    Ok(encode_collapsed_patch_owned_refs(&collapsed))
}

/// Apply a single `RowPatch` operand to an existing row blob (`None` = empty row).
pub fn apply_row_patch(existing: Option<&[u8]>, operand: &[u8]) -> Result<Vec<u8>> {
    merge_row_operands(existing, &[operand])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::row::decode::decode_row_entries;
    use izzydb_core::schema::AttributeType;

    fn sample_existing() -> Vec<u8> {
        // Build a RowView via encode_row against a tiny schema-less path: use merge from None.
        let patch = encode_row_patch(&[
            (1, AttributeValue::String("alpha".into())),
            (2, AttributeValue::Int(7)),
            (4, AttributeValue::Bool(true)),
        ])
        .unwrap();
        merge_row_operands(None, &[&patch]).unwrap()
    }

    #[test]
    fn row_patch_all_value_kinds_roundtrip() {
        let existing = sample_existing();
        let patch = encode_row_patch(&[
            (1, AttributeValue::String("beta".into())),
            (2, AttributeValue::Null),
            (5, AttributeValue::Float(2.5)),
            (6, AttributeValue::Uint(9)),
            (7, AttributeValue::StringArray(vec!["a".into(), "b".into()])),
            (8, AttributeValue::IntArray(vec![-1, 2])),
            (9, AttributeValue::UintArray(vec![3, 4])),
            (10, AttributeValue::Bool(false)),
        ])
        .unwrap();
        let merged = apply_row_patch(Some(&existing), &patch).unwrap();
        let entries = decode_row_entries(&merged).unwrap();
        assert_eq!(
            entries,
            vec![
                (1, AttributeValue::String("beta".into())),
                (4, AttributeValue::Bool(true)),
                (5, AttributeValue::Float(2.5)),
                (6, AttributeValue::Uint(9)),
                (7, AttributeValue::StringArray(vec!["a".into(), "b".into()])),
                (8, AttributeValue::IntArray(vec![-1, 2])),
                (9, AttributeValue::UintArray(vec![3, 4])),
                (10, AttributeValue::Bool(false)),
            ]
        );
        let view = RowView::parse(&merged).unwrap();
        let _ = AttributeType::Int;
        // NULL removal: attr 2 gone
        assert!(view.decode_field(2).unwrap().is_none());
    }

    #[test]
    fn row_patch_preserves_vector_flag_and_none_base() {
        // encode with has_vector via crate::encode_row needs schema; instead craft through merge then flip flag byte.
        let patch = encode_row_patch(&[(1, AttributeValue::Int(1))]).unwrap();
        let mut merged = merge_row_operands(None, &[&patch]).unwrap();
        assert_eq!(merged[1], 0);
        merged[1] = ROW_FLAG_HAS_VECTOR;
        let patch2 = encode_row_patch(&[(2, AttributeValue::Int(2))]).unwrap();
        let merged2 = apply_row_patch(Some(&merged), &patch2).unwrap();
        assert!(RowView::parse(&merged2).unwrap().has_vector());
        // None base
        let from_none = merge_row_operands(None, &[&patch2]).unwrap();
        assert_eq!(RowView::parse(&from_none).unwrap().len(), 1);
    }

    #[test]
    fn row_patch_partial_then_full_associativity() {
        let existing = sample_existing();
        let p1 = encode_row_patch(&[
            (1, AttributeValue::String("one".into())),
            (2, AttributeValue::Null),
        ])
        .unwrap();
        let p2 = encode_row_patch(&[
            (1, AttributeValue::String("two".into())),
            (3, AttributeValue::Uint(3)),
        ])
        .unwrap();
        let direct = merge_row_operands(Some(&existing), &[&p1, &p2]).unwrap();
        let combined = partial_merge_row_operands(&[&p1, &p2]).unwrap();
        let via_partial = merge_row_operands(Some(&existing), &[&combined]).unwrap();
        assert_eq!(direct, via_partial);
        // NULL preserved through partial: attr 2 removed
        let entries = decode_row_entries(&via_partial).unwrap();
        assert!(!entries.iter().any(|&(id, _)| id == 2));
        assert!(entries.contains(&(1, AttributeValue::String("two".into()))));
    }

    #[test]
    fn row_patch_rejects_corruption() {
        assert!(decode_row_patch(&[]).is_err());
        assert!(decode_row_patch(&[9, 0, 0]).is_err());
        let mut bad = encode_row_patch(&[(1, AttributeValue::Int(1))]).unwrap();
        bad[6] = 9; // reserved dir byte
        assert!(decode_row_patch(&bad).is_err());
    }
}
