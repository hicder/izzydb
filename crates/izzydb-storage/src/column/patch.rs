use std::collections::BTreeMap;

use izzydb_core::error::{Result, TreeError};
use izzydb_core::schema::{AttributeType, AttributeValue};

use super::{ColumnBlockBuilder, ColumnBlockView};

const VERSION: u8 = 1;
const HEADER_LEN: usize = 6;

/// Encode typed updates to a column block. Null clears an individual slot.
/// When replacing, omitted slots are also cleared.
pub fn encode_column_block_patch(
    attr_type: AttributeType,
    replace: bool,
    slots: &BTreeMap<u8, AttributeValue>,
) -> Result<Vec<u8>> {
    let count = slots.len();
    let mut bytes = vec![VERSION, u8::from(replace), attr_type.as_u8(), 0];
    bytes.extend_from_slice(&(count as u16).to_le_bytes());
    bytes.extend(slots.keys().copied());
    let bitmap = bytes.len();
    bytes.resize(bitmap + count.div_ceil(8), 0);
    for (index, value) in slots.values().enumerate() {
        if matches!(value, AttributeValue::Null) {
            continue;
        }
        bytes[bitmap + index / 8] |= 1 << (index % 8);
        match (attr_type, value) {
            (AttributeType::Bool, AttributeValue::Bool(value)) => bytes.push(u8::from(*value)),
            (AttributeType::Int, AttributeValue::Int(value)) => {
                bytes.extend_from_slice(&value.to_le_bytes())
            }
            (AttributeType::Uint, AttributeValue::Uint(value)) => {
                bytes.extend_from_slice(&value.to_le_bytes())
            }
            (AttributeType::Float, AttributeValue::Float(value)) if !value.is_nan() => {
                bytes.extend_from_slice(&value.to_le_bytes())
            }
            (AttributeType::String, AttributeValue::String(value)) => {
                write_string(&mut bytes, value)
            }
            (AttributeType::StringArray, AttributeValue::StringArray(values)) => {
                bytes.extend_from_slice(&(values.len() as u32).to_le_bytes());
                for value in values {
                    write_string(&mut bytes, value);
                }
            }
            (AttributeType::IntArray, AttributeValue::IntArray(values)) => {
                bytes.extend_from_slice(&(values.len() as u32).to_le_bytes());
                for value in values {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
            (AttributeType::UintArray, AttributeValue::UintArray(values)) => {
                bytes.extend_from_slice(&(values.len() as u32).to_le_bytes());
                for value in values {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
            _ => {
                return Err(TreeError::InvalidConfig(
                    "column patch value does not match its type".into(),
                ));
            }
        }
    }
    Ok(bytes)
}

fn write_string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend_from_slice(&(value.len() as u32).to_le_bytes());
    bytes.extend_from_slice(value.as_bytes());
}

fn take<'a>(bytes: &mut &'a [u8], len: usize) -> Option<&'a [u8]> {
    let (prefix, suffix) = bytes.split_at_checked(len)?;
    *bytes = suffix;
    Some(prefix)
}

fn read_len(bytes: &mut &[u8]) -> Option<usize> {
    Some(u32::from_le_bytes(take(bytes, 4)?.try_into().ok()?) as usize)
}

fn read_string(bytes: &mut &[u8]) -> Option<String> {
    let len = read_len(bytes)?;
    Some(std::str::from_utf8(take(bytes, len)?).ok()?.to_owned())
}

fn read_value(attr_type: AttributeType, bytes: &mut &[u8]) -> Option<AttributeValue> {
    Some(match attr_type {
        AttributeType::Bool => AttributeValue::Bool(match take(bytes, 1)?[0] {
            0 => false,
            1 => true,
            _ => return None,
        }),
        AttributeType::Int => {
            AttributeValue::Int(i64::from_le_bytes(take(bytes, 8)?.try_into().ok()?))
        }
        AttributeType::Uint => {
            AttributeValue::Uint(u64::from_le_bytes(take(bytes, 8)?.try_into().ok()?))
        }
        AttributeType::Float => {
            let value = f64::from_le_bytes(take(bytes, 8)?.try_into().ok()?);
            if value.is_nan() {
                return None;
            }
            AttributeValue::Float(value)
        }
        AttributeType::String => AttributeValue::String(read_string(bytes)?),
        AttributeType::StringArray => {
            let count = read_len(bytes)?;
            if count > bytes.len() / 4 {
                return None;
            }
            AttributeValue::StringArray(
                (0..count)
                    .map(|_| read_string(bytes))
                    .collect::<Option<_>>()?,
            )
        }
        AttributeType::IntArray => {
            let count = read_len(bytes)?;
            AttributeValue::IntArray(
                take(bytes, count.checked_mul(8)?)?
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .copied()
                    .map(i64::from_le_bytes)
                    .collect(),
            )
        }
        AttributeType::UintArray => {
            let count = read_len(bytes)?;
            AttributeValue::UintArray(
                take(bytes, count.checked_mul(8)?)?
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .copied()
                    .map(u64::from_le_bytes)
                    .collect(),
            )
        }
    })
}

fn replay<'a>(
    operands: impl IntoIterator<Item = &'a [u8]>,
) -> Option<(AttributeType, bool, BTreeMap<u8, AttributeValue>)> {
    let mut attr_type = None;
    let mut replace = false;
    let mut slots = BTreeMap::new();
    for mut bytes in operands {
        let header = take(&mut bytes, HEADER_LEN)?;
        if header[0] != VERSION || header[1] > 1 || header[3] != 0 {
            return None;
        }
        let kind = AttributeType::from_u8(header[2]).ok()?;
        if attr_type
            .replace(kind)
            .is_some_and(|previous| previous != kind)
        {
            return None;
        }
        let count = u16::from_le_bytes([header[4], header[5]]) as usize;
        let updated = take(&mut bytes, count)?;
        let present = take(&mut bytes, count.div_ceil(8))?;
        if count > 256 || !updated.windows(2).all(|pair| pair[0] < pair[1]) {
            return None;
        }
        if header[1] == 1 {
            replace = true;
            slots.clear();
        }
        for (index, &slot) in updated.iter().enumerate() {
            let value = if present[index / 8] & (1 << (index % 8)) == 0 {
                AttributeValue::Null
            } else {
                read_value(kind, &mut bytes)?
            };
            slots.insert(slot, value);
        }
        if !bytes.is_empty() {
            return None;
        }
    }
    Some((attr_type?, replace, slots))
}

/// Apply ordered patches to a base block, producing a valid block even when empty.
pub fn merge_column_block_patches<'a>(
    base: Option<&[u8]>,
    operands: impl IntoIterator<Item = &'a [u8]>,
) -> Option<Vec<u8>> {
    let (attr_type, replace, slots) = replay(operands)?;
    let mut builder = ColumnBlockBuilder::new(attr_type);
    let base = match base {
        Some(bytes) => {
            let view = ColumnBlockView::parse(bytes).ok()?;
            if view.attr_type != attr_type {
                return None;
            }
            (!replace).then_some(view)
        }
        None => None,
    };
    if let Some(base) = base {
        for slot in 0..=u8::MAX {
            if let Some(value) = slots.get(&slot) {
                builder.set_attr_value(slot, value).ok()?;
            } else if base.is_present(slot) {
                builder
                    .set_attr_value(slot, &base.decode_attr_value(slot).ok()?)
                    .ok()?;
            }
        }
    } else {
        for (slot, value) in slots {
            builder.set_attr_value(slot, &value).ok()?;
        }
    }
    Some(builder.encode())
}

/// Combine column patches, retaining replacement semantics and explicit clears.
pub fn combine_column_block_patches<'a>(
    operands: impl IntoIterator<Item = &'a [u8]>,
) -> Option<Vec<u8>> {
    let (attr_type, replace, slots) = replay(operands)?;
    encode_column_block_patch(attr_type, replace, &slots).ok()
}
