use std::collections::BTreeMap;

use super::{RowView, writer::encode_fields};
use crate::*;
use izzydb_core::config::AttrId;
use izzydb_core::error::Result;
use izzydb_core::schema::{AttributeValue, CollectionSchema};

const VERSION: u8 = 1;
const PATCH_HEADER_LEN: usize = 3;

/// Encode sorted attribute changes for an in-place row merge. Null clears a field.
pub fn encode_row_patch(
    changes: &BTreeMap<AttrId, AttributeValue>,
    schema: &CollectionSchema,
) -> Result<Vec<u8>> {
    encode_fields(
        changes.iter().map(|(&id, value)| (id, value)),
        VERSION,
        None,
        schema,
    )
}

type RawField<'a> = (AttrId, (u8, &'a [u8]));

fn visit_fields<'a>(
    bytes: &'a [u8],
    header: usize,
    count: usize,
    mut visit: impl FnMut(RawField<'a>),
) -> Option<()> {
    let dir_end = header + count * ROW_DIR_ENTRY_LEN;
    bytes.get(..dir_end)?;
    let mut previous = None;
    for index in 0..count {
        let entry = header + index * ROW_DIR_ENTRY_LEN;
        let id = u16::from_le_bytes(bytes[entry..entry + 2].try_into().ok()?);
        let kind = bytes[entry + 2];
        if previous.is_some_and(|prev| prev >= id)
            || kind > ROW_VAL_UINT_ARRAY
            || bytes[entry + 3] != 0
        {
            return None;
        }
        previous = Some(id);
        let start = u32::from_le_bytes(bytes[entry + 4..entry + 8].try_into().ok()?) as usize;
        let end = if index + 1 == count {
            bytes.len()
        } else {
            u32::from_le_bytes(bytes[entry + 12..entry + 16].try_into().ok()?) as usize
        };
        if start < dir_end
            || (index == 0 && start != dir_end)
            || (kind == ROW_VAL_NULL && start != end)
        {
            return None;
        }
        visit((id, (kind, bytes.get(start..end)?)));
    }
    Some(())
}

fn collapse<'a>(
    operands: impl IntoIterator<Item = &'a [u8]>,
) -> Option<BTreeMap<AttrId, (u8, &'a [u8])>> {
    let mut fields = BTreeMap::new();
    for bytes in operands {
        if *bytes.first()? != VERSION {
            return None;
        }
        let count = u16::from_le_bytes(bytes.get(1..3)?.try_into().ok()?);
        visit_fields(
            bytes,
            PATCH_HEADER_LEN,
            usize::from(count),
            |(id, field)| {
                fields.insert(id, field);
            },
        )?;
    }
    Some(fields)
}

fn encode<'a>(
    fields: impl ExactSizeIterator<Item = RawField<'a>>,
    flags: Option<u8>,
) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    let header = if let Some(flags) = flags {
        bytes.extend_from_slice(&[ROW_FORMAT_V3, flags]);
        ROW_HEADER_LEN
    } else {
        bytes.push(VERSION);
        PATCH_HEADER_LEN
    };
    bytes.extend_from_slice(&u16::try_from(fields.len()).ok()?.to_le_bytes());
    bytes.resize(header + fields.len() * ROW_DIR_ENTRY_LEN, 0);
    for (index, (id, (kind, payload))) in fields.enumerate() {
        let entry = header + index * ROW_DIR_ENTRY_LEN;
        let offset = u32::try_from(bytes.len()).ok()?;
        bytes[entry..entry + 2].copy_from_slice(&id.to_le_bytes());
        bytes[entry + 2] = kind;
        bytes[entry + 4..entry + 8].copy_from_slice(&offset.to_le_bytes());
        bytes.extend_from_slice(payload);
    }
    Some(bytes)
}

/// Apply row patches to a packed row while copying untouched fields as raw bytes.
pub fn merge_row_patches<'a>(
    base: Option<&'a [u8]>,
    operands: impl IntoIterator<Item = &'a [u8]>,
) -> Option<Vec<u8>> {
    let updates = collapse(operands)?;
    let mut updates = updates.into_iter().peekable();
    let mut fields = Vec::new();
    let mut flags = 0;
    if let Some(base) = base {
        let row = RowView::parse(base).ok()?;
        flags = base[1];
        fields.reserve(row.len());
        visit_fields(base, ROW_HEADER_LEN, row.len(), |field| {
            let (id, _) = field;
            while updates.peek().is_some_and(|&(update_id, _)| update_id < id) {
                let (id, (kind, payload)) = updates.next().unwrap();
                if kind != ROW_VAL_NULL {
                    fields.push((id, (kind, payload)));
                }
            }
            if let Some((id, (kind, payload))) = updates.next_if(|&(update_id, _)| update_id == id)
            {
                if kind != ROW_VAL_NULL {
                    fields.push((id, (kind, payload)));
                }
            } else {
                fields.push(field);
            }
        })?;
    }
    fields.extend(updates.filter(|&(_, (kind, _))| kind != ROW_VAL_NULL));
    encode(fields.into_iter(), Some(flags))
}

/// Combine ordered row patches, preserving explicit clears.
pub fn combine_row_patches<'a>(operands: impl IntoIterator<Item = &'a [u8]>) -> Option<Vec<u8>> {
    encode(collapse(operands)?.into_iter(), None)
}
