//! `RowPatch` merge operand for `cf_rows`.
//!
//! A `RowPatch` sets or clears individual attributes of a packed row without rewriting the whole
//! document. RocksDB folds operands into the base row blob with [`full_merge_row_patches`] and
//! collapses operand chains with [`partial_merge_row_patches`]; both are pure functions so the
//! storage crate only has to wrap them in a `MergeOperator`.
//!
//! ```text
//! [version: u8 = 0x01]
//! [count: u16 LE]
//! [dir: count × 8 bytes, strictly ascending attr_id]:
//!   [attr_id: u16 LE][kind: u8][reserved: u8 = 0][offset: u32 LE]
//! [payloads...]   // byte-identical to RowView v3 payloads; ROW_VAL_NULL has no payload
//! ```

use std::collections::BTreeMap;

use izzydb_core::config::AttrId;
use izzydb_core::error::{Result, TreeError};
use izzydb_core::schema::{AttributeValue, Attributes, CollectionSchema};

use super::writer::push_value_payload;
use super::*;
use super::super::*;

/// Binary version byte of the `RowPatch` operand format.
pub const ROW_PATCH_VERSION: u8 = 0x01;

/// Accumulates `(attr_id, value)` edits and encodes them as a `RowPatch` operand.
///
/// Setting an attribute to [`AttributeValue::Null`] encodes a clear: once merged, the field is
/// absent from the row (the same state `Collection::patch` produces for `Null`).
///
/// ```text
/// let mut b = RowPatchBuilder::new();
/// b.set(7, "score", &AttributeValue::Int(5))?;   // set attr 7
/// b.set(9, "tag", &AttributeValue::Null)?;       // clear attr 9
/// let operand = b.encode();
/// ```
#[derive(Debug, Default, Clone)]
pub struct RowPatchBuilder {
    /// `attr_id -> (kind, payload)`; later `set` calls on the same id win.
    entries: BTreeMap<AttrId, (u8, Vec<u8>)>,
}

impl RowPatchBuilder {
    /// Create an empty patch.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record `attr_id := val` (`Null` clears the attribute). `name` is only used in errors.
    pub fn set(&mut self, attr_id: AttrId, name: &str, val: &AttributeValue) -> Result<()> {
        let mut payload = Vec::new();
        let kind = push_value_payload(&mut payload, val, || name.to_string())?;
        self.entries.insert(attr_id, (kind, payload));
        Ok(())
    }

    /// True when no attribute has been recorded.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Encode the operand.
    pub fn encode(&self) -> Vec<u8> {
        encode_patch_entries(self.entries.iter().map(|(&id, (k, p))| (id, *k, p.as_slice())))
    }
}

/// Encode `attrs` (name-keyed) as a `RowPatch` operand using `schema` to resolve attribute ids.
pub fn encode_row_patch(schema: &CollectionSchema, attrs: &Attributes) -> Result<Vec<u8>> {
    let mut b = RowPatchBuilder::new();
    for (name, val) in attrs {
        let entry = schema
            .get_by_name(name)
            .ok_or_else(|| TreeError::InvalidAttribute {
                name: name.clone(),
                reason: "attribute is not declared in collection schema".into(),
            })?;
        b.set(entry.id, name, val)?;
    }
    Ok(b.encode())
}

fn encode_patch_entries<'a>(
    entries: impl ExactSizeIterator<Item = (AttrId, u8, &'a [u8])>,
) -> Vec<u8> {
    let count = entries.len();
    let dir_end = 3 + count * ROW_DIR_ENTRY_LEN;
    let mut buf = Vec::with_capacity(dir_end + count * 12);
    buf.push(ROW_PATCH_VERSION);
    buf.extend_from_slice(&(count as u16).to_le_bytes());
    buf.resize(dir_end, 0);
    for (idx, (attr_id, kind, payload)) in entries.enumerate() {
        let offset = buf.len() as u32;
        buf.extend_from_slice(payload);
        let off = 3 + idx * ROW_DIR_ENTRY_LEN;
        buf[off..off + 2].copy_from_slice(&attr_id.to_le_bytes());
        buf[off + 2] = kind;
        buf[off + 3] = 0;
        buf[off + 4..off + 8].copy_from_slice(&offset.to_le_bytes());
    }
    buf
}

/// Parse a `RowPatch` operand into `(attr_id, kind, payload)` entries.
fn parse_patch(bytes: &[u8]) -> Result<Vec<(AttrId, u8, &[u8])>> {
    if bytes.len() < 3 {
        return Err(TreeError::CorruptedData("cf_rows patch too short".into()));
    }
    if bytes[0] != ROW_PATCH_VERSION {
        return Err(TreeError::CorruptedData(format!(
            "unsupported cf_rows patch version: {}",
            bytes[0]
        )));
    }
    let count = u16::from_le_bytes([bytes[1], bytes[2]]) as usize;
    let dir_end = 3 + count * ROW_DIR_ENTRY_LEN;
    if bytes.len() < dir_end {
        return Err(TreeError::CorruptedData(
            "cf_rows patch directory truncated".into(),
        ));
    }
    let offset_at = |idx: usize| -> usize {
        let off = 3 + idx * ROW_DIR_ENTRY_LEN;
        u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize
    };
    let mut out = Vec::with_capacity(count);
    let mut prev: Option<AttrId> = None;
    for idx in 0..count {
        let off = 3 + idx * ROW_DIR_ENTRY_LEN;
        let attr_id = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
        let kind = bytes[off + 2];
        if prev.is_some_and(|p| p >= attr_id) {
            return Err(TreeError::CorruptedData(
                "cf_rows patch directory not strictly ascending".into(),
            ));
        }
        prev = Some(attr_id);
        let start = offset_at(idx);
        let end = if idx + 1 < count {
            offset_at(idx + 1)
        } else {
            bytes.len()
        };
        if start < dir_end || start > end || end > bytes.len() {
            return Err(TreeError::CorruptedData(
                "cf_rows patch payload out of bounds".into(),
            ));
        }
        out.push((attr_id, kind, &bytes[start..end]));
    }
    Ok(out)
}

/// Collapse operands (oldest first) into a last-writer-wins map.
fn collapse_operands<'a>(
    operands: impl IntoIterator<Item = &'a [u8]>,
) -> Result<BTreeMap<AttrId, (u8, &'a [u8])>> {
    let mut map: BTreeMap<AttrId, (u8, &'a [u8])> = BTreeMap::new();
    for op in operands {
        for (attr_id, kind, payload) in parse_patch(op)? {
            map.insert(attr_id, (kind, payload));
        }
    }
    Ok(map)
}

/// Combine `operands` (oldest first) into a single `RowPatch`, preserving `ROW_VAL_NULL` clears.
pub fn partial_merge_row_patches<'a>(
    operands: impl IntoIterator<Item = &'a [u8]>,
) -> Result<Vec<u8>> {
    let map = collapse_operands(operands)?;
    Ok(encode_patch_entries(
        map.iter().map(|(&id, &(k, p))| (id, k, p)),
    ))
}

/// Apply `operands` (oldest first) to the base row `existing` and return a valid `RowView` v3
/// blob. Untouched attributes are copied as raw byte slices. `ROW_FLAG_HAS_VECTOR` is preserved;
/// a missing base row starts from an empty row without the flag.
pub fn full_merge_row_patches<'a>(
    existing: Option<&[u8]>,
    operands: impl IntoIterator<Item = &'a [u8]>,
) -> Result<Vec<u8>> {
    let patch = collapse_operands(operands)?;
    let base = existing.map(RowView::parse).transpose()?;
    let base_len = base.as_ref().map_or(0, |v| v.len());
    let has_vector = base.as_ref().is_some_and(|v| v.has_vector());

    let patch: Vec<(AttrId, u8, &[u8])> =
        patch.into_iter().map(|(id, (k, p))| (id, k, p)).collect();
    let mut merged: Vec<(AttrId, u8, &[u8])> = Vec::with_capacity(base_len + patch.len());
    let mut pi = 0usize;
    if let Some(view) = base.as_ref() {
        let raw = view.raw_bytes();
        for idx in 0..view.len() {
            let (attr_id, kind, start, end) = view.dir_entry(idx);
            if start > end || end > raw.len() {
                return Err(TreeError::CorruptedData(
                    "cf_rows entry payload out of bounds".into(),
                ));
            }
            // Patch entries that sort before this base entry are new attributes.
            while pi < patch.len() && patch[pi].0 < attr_id {
                if patch[pi].1 != ROW_VAL_NULL {
                    merged.push(patch[pi]);
                }
                pi += 1;
            }
            if pi < patch.len() && patch[pi].0 == attr_id {
                // The patch entry replaces (or clears) the base entry.
                if patch[pi].1 != ROW_VAL_NULL {
                    merged.push(patch[pi]);
                }
                pi += 1;
            } else {
                merged.push((attr_id, kind, &raw[start..end]));
            }
        }
    }
    for &(id, kind, payload) in &patch[pi..] {
        if kind != ROW_VAL_NULL {
            merged.push((id, kind, payload));
        }
    }

    let count = merged.len();
    let dir_end = ROW_HEADER_LEN + count * ROW_DIR_ENTRY_LEN;
    let payload_len: usize = merged.iter().map(|e| e.2.len()).sum();
    let mut buf = Vec::with_capacity(dir_end + payload_len);
    buf.push(ROW_FORMAT_V3);
    buf.push(if has_vector { ROW_FLAG_HAS_VECTOR } else { 0 });
    buf.extend_from_slice(&(count as u16).to_le_bytes());
    buf.resize(dir_end, 0);
    for (idx, (attr_id, kind, payload)) in merged.into_iter().enumerate() {
        let offset = buf.len() as u32;
        buf.extend_from_slice(payload);
        let off = ROW_HEADER_LEN + idx * ROW_DIR_ENTRY_LEN;
        buf[off..off + 2].copy_from_slice(&attr_id.to_le_bytes());
        buf[off + 2] = kind;
        buf[off + 3] = 0;
        buf[off + 4..off + 8].copy_from_slice(&offset.to_le_bytes());
    }
    Ok(buf)
}
