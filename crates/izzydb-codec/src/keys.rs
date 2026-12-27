
use izzydb_core::config::{
    AttrId, NodeId, RowBlock, RowId, SegmentId, SkipChunk,
    TermId,
};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::schema::ScalarValue;
use super::*;

// Key builders & decoders
// ---------------------------------------------------------------------------

/// Build a 9-byte `cf_records` row key: `REC_ROW_TAG || row (u64 BE)`.
#[inline]
pub fn row_key(row: RowId) -> [u8; 9] {
    let r = row.to_be_bytes();
    [REC_ROW_TAG, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]]
}

/// Decode a `cf_records` row key into its [`RowId`].
#[inline]
pub fn decode_row_key(bytes: &[u8]) -> Result<RowId> {
    if bytes.len() != 9 {
        return Err(TreeError::CorruptedData(format!(
            "cf_records row_key expected 9 bytes, got {}",
            bytes.len()
        )));
    }
    if bytes[0] != REC_ROW_TAG {
        return Err(TreeError::CorruptedData(format!(
            "cf_records row_key expected tag {REC_ROW_TAG:#04x}, got {:#04x}",
            bytes[0]
        )));
    }
    Ok(RowId::from_be_bytes(bytes[1..9].try_into().unwrap()))
}

#[inline]
fn slab_key(tag: u8, seg: SegmentId, sub_id: u32) -> [u8; 9] {
    let s = seg.to_be_bytes();
    let b = sub_id.to_be_bytes();
    [tag, s[0], s[1], s[2], s[3], b[0], b[1], b[2], b[3]]
}

#[inline]
fn decode_slab_key(bytes: &[u8], expected_tag: u8, name: &str) -> Result<(SegmentId, u32)> {
    if bytes.len() != 9 {
        return Err(TreeError::CorruptedData(format!(
            "cf_slabs {name} expected 9 bytes, got {}",
            bytes.len()
        )));
    }
    if bytes[0] != expected_tag {
        return Err(TreeError::CorruptedData(format!(
            "cf_slabs {name} expected tag {expected_tag:#04x}, got {:#04x}",
            bytes[0]
        )));
    }
    Ok((
        SegmentId::from_be_bytes(bytes[1..5].try_into().unwrap()),
        u32::from_be_bytes(bytes[5..9].try_into().unwrap()),
    ))
}

/// Build a 9-byte `cf_slabs` doc-ID block key:
/// `SLAB_DOC_IDS_TAG || seg (u32 BE) || block (u32 BE)`.
#[inline]
pub fn doc_id_block_key(seg: SegmentId, block: u32) -> [u8; 9] {
    slab_key(SLAB_DOC_IDS_TAG, seg, block)
}

/// Decode a `cf_slabs` doc-ID block key into `(SegmentId, block)`.
#[inline]
pub fn decode_doc_id_block_key(bytes: &[u8]) -> Result<(SegmentId, u32)> {
    decode_slab_key(bytes, SLAB_DOC_IDS_TAG, "doc_id_block_key")
}

/// Build a 9-byte `cf_slabs` sealed vector-chunk key:
/// `SLAB_VECTOR_CHUNKS_TAG || seg (u32 BE) || chunk_idx (u32 BE)`.
#[inline]
pub fn vector_chunk_key(seg: SegmentId, chunk: u32) -> [u8; 9] {
    slab_key(SLAB_VECTOR_CHUNKS_TAG, seg, chunk)
}

/// Decode a `cf_slabs` sealed vector-chunk key into `(SegmentId, chunk_idx)`.
#[inline]
pub fn decode_vector_chunk_key(bytes: &[u8]) -> Result<(SegmentId, u32)> {
    decode_slab_key(bytes, SLAB_VECTOR_CHUNKS_TAG, "vector_chunk_key")
}

/// Build a 9-byte `cf_slabs` open-segment vector key:
/// `SLAB_OPEN_VECTORS_TAG || row.seg (u32 BE) || row.local (u32 BE)`.
#[inline]
pub fn open_vector_key(row: RowId) -> [u8; 9] {
    slab_key(SLAB_OPEN_VECTORS_TAG, row.seg(), row.local())
}

/// Decode a `cf_slabs` open-segment vector key into its [`RowId`].
#[inline]
pub fn decode_open_vector_key(bytes: &[u8]) -> Result<RowId> {
    let (seg, local) = decode_slab_key(bytes, SLAB_OPEN_VECTORS_TAG, "open_vector_key")?;
    Ok(RowId::new(seg, local))
}

/// Build an inclusive-exclusive segment range for any leading-tagged CF:
/// `([tag || seg], [tag || seg + 1])`, or `None` when `seg == u32::MAX`.
#[inline]
pub fn tagged_seg_range(tag: u8, seg: SegmentId) -> Option<([u8; 5], [u8; 5])> {
    let next = seg.checked_add(1)?;
    let mut lo = [tag; 5];
    lo[1..].copy_from_slice(&seg.to_be_bytes());
    let mut hi = [tag; 5];
    hi[1..].copy_from_slice(&next.to_be_bytes());
    Some((lo, hi))
}

/// Build the inclusive-exclusive segment range for one `cf_slabs` tag:
/// `([tag || seg], [tag || seg + 1])`, or `None` when `seg == u32::MAX`.
#[inline]
pub fn slab_seg_range(tag: u8, seg: SegmentId) -> Option<([u8; 5], [u8; 5])> {
    tagged_seg_range(tag, seg)
}

/// Smallest byte string strictly greater than every key starting with `prefix`, or `None`
/// when `prefix` is empty or consists entirely of `0xFF` bytes.
#[inline]
pub fn prefix_upper_bound(prefix: &[u8]) -> Option<Vec<u8>> {
    let mut out = prefix.to_vec();
    while let Some(last) = out.pop() {
        if last != 0xFF {
            out.push(last + 1);
            return Some(out);
        }
    }
    None
}

/// Build a 5-byte `default` CF node-summary key: `NODE_SUMMARY_TAG || node_id (u32 BE)`.
#[inline]
pub fn node_summary_key(node_id: NodeId) -> [u8; 5] {
    let id = node_id.to_be_bytes();
    [NODE_SUMMARY_TAG, id[0], id[1], id[2], id[3]]
}

/// Build a 9-byte `cf_slabs` 0x04 RaBitQ chunk key:
/// `SLAB_RABITQ_CODES_TAG || seg (u32 BE) || chunk_idx (u32 BE)`.
#[inline]
pub fn rabitq_chunk_key(seg: SegmentId, chunk: u32) -> [u8; 9] {
    slab_key(SLAB_RABITQ_CODES_TAG, seg, chunk)
}

/// Decode a `cf_slabs` 0x04 RaBitQ chunk key into `(SegmentId, chunk_idx)`.
#[inline]
pub fn decode_rabitq_chunk_key(bytes: &[u8]) -> Result<(SegmentId, u32)> {
    decode_slab_key(bytes, SLAB_RABITQ_CODES_TAG, "rabitq_chunk_key")
}

/// 3-byte untagged prefix (`attr_id BE || type_tag`) used as the value prefix of
/// `cf_postings` 0x01 keys and directly for `default[0x06]` counts.
#[inline]
pub fn encode_attr_prefix(attr_id: AttrId, type_tag: u8) -> [u8; 3] {
    let id = attr_id.to_be_bytes();
    [id[0], id[1], type_tag]
}

/// Build an index value key (`attr_id BE || type_tag || encoded_val`) for `default[0x06]` counts
/// and as the untagged value prefix of `cf_postings` 0x01 keys.
#[inline]
pub fn encode_present_attr_key(attr_id: AttrId) -> Vec<u8> {
    encode_attr_prefix(attr_id, TAG_PRESENT).to_vec()
}

/// Build an index value key: `attr_id (u16 BE) || type_tag (u8) || encoded_val`.
pub fn encode_scalar_attr_key(attr_id: AttrId, val: &ScalarValue) -> Result<Vec<u8>> {
    let mut key = Vec::with_capacity(16);
    key.extend_from_slice(&attr_id.to_be_bytes());
    key.push(0); // placeholder for type_tag
    let tag = encode_scalar_val_bytes(val, &mut key)?;
    key[2] = tag;
    Ok(key)
}

/// Build a variable-length `cf_postings` 0x01 value-major attribute posting key:
/// `POSTING_ATTR_TAG || attr_id (u16 BE) || type_tag (u8) || encoded_val || seg (u32 BE)`.
#[inline]
pub fn posting_key(attr_id: AttrId, type_tag: u8, encoded_val: &[u8], seg: SegmentId) -> Vec<u8> {
    let mut key = Vec::with_capacity(8 + encoded_val.len());
    key.push(POSTING_ATTR_TAG);
    key.extend_from_slice(&encode_attr_prefix(attr_id, type_tag));
    key.extend_from_slice(encoded_val);
    key.extend_from_slice(&seg.to_be_bytes());
    key
}

/// Build a `cf_postings` 0x01 key from an untagged `attr_key`
/// (`attr_id BE || type_tag || encoded_val`) and `seg`.
#[inline]
pub fn make_posting_key(attr_key: &[u8], seg: SegmentId) -> Vec<u8> {
    debug_assert!(attr_key.len() >= 3);
    let mut key = Vec::with_capacity(1 + attr_key.len() + 4);
    key.push(POSTING_ATTR_TAG);
    key.extend_from_slice(attr_key);
    key.extend_from_slice(&seg.to_be_bytes());
    key
}

/// Split a `cf_postings` 0x01 key into `(untagged_attr_key, seg)`.
///
/// Validates the leading `POSTING_ATTR_TAG` and minimum length (8 bytes). Valid even when
/// `encoded_val` contains embedded `0x00` bytes because `seg` is fixed-width 4 bytes at the tail
/// and `encoded_val` is self-delimiting.
#[inline]
pub fn split_posting_key(key: &[u8]) -> Result<(&[u8], SegmentId)> {
    if key.len() < 8 {
        return Err(TreeError::CorruptedData(format!(
            "cf_postings attr key too short: {}",
            key.len()
        )));
    }
    if key[0] != POSTING_ATTR_TAG {
        return Err(TreeError::CorruptedData(format!(
            "cf_postings attr key expected tag {POSTING_ATTR_TAG:#04x}, got {:#04x}",
            key[0]
        )));
    }
    let split = key.len() - 4;
    let seg = u32::from_be_bytes(key[split..].try_into().unwrap());
    Ok((&key[1..split], seg))
}

/// Split a `cf_postings` 0x01 key into `(attr_id, type_tag, encoded_val, seg)`.
#[inline]
pub fn split_posting_key_parts(key: &[u8]) -> Result<(AttrId, u8, &[u8], SegmentId)> {
    let (prefix, seg) = split_posting_key(key)?;
    let attr_id = u16::from_be_bytes([prefix[0], prefix[1]]);
    let type_tag = prefix[2];
    Ok((attr_id, type_tag, &prefix[3..], seg))
}


/// Build a 13-byte `cf_records` 0x03 FTS position block key:
/// `REC_FTS_POS_TAG || term_id BE || seg BE || block BE`.
#[inline]
pub fn fts_block_key(term: TermId, seg: SegmentId, block: u32) -> [u8; 13] {
    let t = term.to_be_bytes();
    let s = seg.to_be_bytes();
    let b = block.to_be_bytes();
    [
        REC_FTS_POS_TAG, t[0], t[1], t[2], t[3], s[0], s[1], s[2], s[3], b[0], b[1], b[2], b[3],
    ]
}

#[inline]
pub fn fts_block_key_coord(term: TermId, block: RowBlock) -> [u8; 13] {
    fts_block_key(term, block.seg(), block.block())
}

#[inline]
pub fn decode_fts_block_key(bytes: &[u8]) -> Result<(TermId, RowBlock)> {
    if bytes.len() != 13 {
        return Err(TreeError::CorruptedData(format!(
            "cf_records fts_block_key expected 13 bytes, got {}",
            bytes.len()
        )));
    }
    if bytes[0] != REC_FTS_POS_TAG {
        return Err(TreeError::CorruptedData(format!(
            "cf_records fts_block_key expected tag {REC_FTS_POS_TAG:#04x}, got {:#04x}",
            bytes[0]
        )));
    }
    let term = u32::from_be_bytes(bytes[1..5].try_into().unwrap());
    let seg = u32::from_be_bytes(bytes[5..9].try_into().unwrap());
    let block = u32::from_be_bytes(bytes[9..13].try_into().unwrap());
    Ok((term, RowBlock::new(seg, block)))
}

/// Build a 13-byte `cf_postings` 0x02 FTS skip-chunk key:
/// `POSTING_FTS_SKIP_TAG || term_id BE || seg BE || chunk BE`.
#[inline]
pub fn fts_chunk_key(term: TermId, seg: SegmentId, chunk: u32) -> [u8; 13] {
    let t = term.to_be_bytes();
    let s = seg.to_be_bytes();
    let c = chunk.to_be_bytes();
    [
        POSTING_FTS_SKIP_TAG, t[0], t[1], t[2], t[3], s[0], s[1], s[2], s[3], c[0], c[1], c[2], c[3],
    ]
}

#[inline]
pub fn fts_chunk_key_coord(term: TermId, chunk: SkipChunk) -> [u8; 13] {
    fts_chunk_key(term, chunk.seg(), chunk.chunk())
}

#[inline]
pub fn decode_fts_chunk_key(bytes: &[u8]) -> Result<(TermId, SkipChunk)> {
    if bytes.len() != 13 {
        return Err(TreeError::CorruptedData(format!(
            "cf_postings fts_chunk_key expected 13 bytes, got {}",
            bytes.len()
        )));
    }
    if bytes[0] != POSTING_FTS_SKIP_TAG {
        return Err(TreeError::CorruptedData(format!(
            "cf_postings fts_chunk_key expected tag {POSTING_FTS_SKIP_TAG:#04x}, got {:#04x}",
            bytes[0]
        )));
    }
    let term = u32::from_be_bytes(bytes[1..5].try_into().unwrap());
    let seg = u32::from_be_bytes(bytes[5..9].try_into().unwrap());
    let chunk = u32::from_be_bytes(bytes[9..13].try_into().unwrap());
    Ok((term, SkipChunk::new(seg, chunk)))
}

/// 5-byte prefix (`POSTING_FTS_SKIP_TAG || term_id BE`) for `cf_postings` 0x02 term scans.
#[inline]
pub fn fts_chunk_term_prefix(term_id: TermId) -> [u8; 5] {
    let t = term_id.to_be_bytes();
    [POSTING_FTS_SKIP_TAG, t[0], t[1], t[2], t[3]]
}

/// Exclusive upper bound for one term's `cf_postings` 0x02 skip range:
/// `0x02 || (term_id + 1)`, or `[0x03]` when `term_id == u32::MAX`.
#[inline]
pub fn fts_chunk_term_upper_bound(term_id: TermId) -> Vec<u8> {
    match term_id.checked_add(1) {
        Some(next) => {
            let t = next.to_be_bytes();
            vec![POSTING_FTS_SKIP_TAG, t[0], t[1], t[2], t[3]]
        }
        None => vec![POSTING_FTS_SKIP_TAG + 1],
    }
}

/// Build a 10-byte doc-len payload key (without the `0x05` `default` CF tag): `attr BE || seg BE || block BE`.
#[inline]
pub fn doc_len_key(attr: AttrId, seg: SegmentId, block: u32) -> [u8; 10] {
    let a = attr.to_be_bytes();
    let s = seg.to_be_bytes();
    let b = block.to_be_bytes();
    [a[0], a[1], s[0], s[1], s[2], s[3], b[0], b[1], b[2], b[3]]
}

#[inline]
pub fn doc_len_key_coord(attr: AttrId, block: RowBlock) -> [u8; 10] {
    doc_len_key(attr, block.seg(), block.block())
}

#[inline]
pub fn decode_doc_len_key(bytes: &[u8]) -> Result<(AttrId, RowBlock)> {
    if bytes.len() != 10 {
        return Err(TreeError::CorruptedData(format!(
            "doc_len_key expected 10 bytes, got {}",
            bytes.len()
        )));
    }
    let attr = u16::from_be_bytes([bytes[0], bytes[1]]);
    let seg = u32::from_be_bytes(bytes[2..6].try_into().unwrap());
    let block = u32::from_be_bytes(bytes[6..10].try_into().unwrap());
    Ok((attr, RowBlock::new(seg, block)))
}

#[inline]
pub fn seg_deletes_key(seg: SegmentId) -> [u8; 5] {
    let s = seg.to_be_bytes();
    [SEG_DELETES_TAG, s[0], s[1], s[2], s[3]]
}

#[inline]
pub fn seg_meta_key(seg: SegmentId) -> [u8; 5] {
    let s = seg.to_be_bytes();
    [SEG_META_TAG, s[0], s[1], s[2], s[3]]
}

#[inline]
pub fn zone_key(seg: SegmentId, attr: AttrId, tag: u8) -> [u8; 8] {
    let s = seg.to_be_bytes();
    let a = attr.to_be_bytes();
    [ZONE_TAG, s[0], s[1], s[2], s[3], a[0], a[1], tag]
}

#[inline]
pub fn column_key(seg: SegmentId, attr: AttrId, block: u32) -> [u8; 10] {
    let s = seg.to_be_bytes();
    let a = attr.to_be_bytes();
    let b = block.to_be_bytes();
    [s[0], s[1], s[2], s[3], a[0], a[1], b[0], b[1], b[2], b[3]]
}

/// Build a 10-byte `cf_columns` chunk-dictionary key:
/// `seg (u32 BE) || attr_id (u16 BE) || (COLUMN_DICT_KEY_BIT | chunk) (u32 BE)`.
///
/// Dictionary keys share the 10-byte data-block layout with bit 31 of the block field set,
/// so segment range deletes and leading-segment compaction filters reclaim them automatically
/// and they sort strictly after data blocks (`0..4095`) for the same `(seg, attr_id)`.
#[inline]
pub fn column_dict_key(seg: SegmentId, attr: AttrId, chunk: u32) -> [u8; 10] {
    column_key(seg, attr, COLUMN_DICT_KEY_BIT | chunk)
}

/// Returns `true` if `key` is a 10-byte `cf_columns` chunk-dictionary key.
#[inline]
pub fn is_column_dict_key(key: &[u8]) -> bool {
    key.len() == 10 && (key[6] & 0x80) != 0
}

/// Decode a `cf_columns` chunk-dictionary key into `(seg, attr_id, chunk)`.
#[inline]
pub fn decode_column_dict_key(key: &[u8]) -> Result<(SegmentId, AttrId, u32)> {
    if !is_column_dict_key(key) {
        return Err(TreeError::CorruptedData(format!(
            "column_dict_key invalid key ({} bytes)",
            key.len()
        )));
    }
    let seg = SegmentId::from_be_bytes(key[0..4].try_into().unwrap());
    let attr = u16::from_be_bytes([key[4], key[5]]);
    let chunk = u32::from_be_bytes(key[6..10].try_into().unwrap()) & !COLUMN_DICT_KEY_BIT;
    Ok((seg, attr, chunk))
}

/// Build a 10-byte `cf_columns` chunk FSST symbol-table key:
/// `seg (u32 BE) || attr_id (u16 BE) || (COLUMN_FSST_KEY_BIT | chunk) (u32 BE)`.
///
/// FSST keys share the 10-byte data-block layout with bit 30 of the block field set, so segment
/// range deletes and leading-segment compaction filters reclaim them automatically. They sort
/// strictly after data blocks (`0..4095`) and before chunk dictionary keys for the same
/// `(seg, attr_id)`.
#[inline]
pub fn column_fsst_key(seg: SegmentId, attr: AttrId, chunk: u32) -> [u8; 10] {
    column_key(seg, attr, COLUMN_FSST_KEY_BIT | chunk)
}

/// Returns `true` if `key` is a 10-byte `cf_columns` chunk FSST symbol-table key.
#[inline]
pub fn is_column_fsst_key(key: &[u8]) -> bool {
    key.len() == 10 && (key[6] & 0xC0) == 0x40
}

/// Decode a `cf_columns` chunk FSST symbol-table key into `(seg, attr_id, chunk)`.
#[inline]
pub fn decode_column_fsst_key(key: &[u8]) -> Result<(SegmentId, AttrId, u32)> {
    if !is_column_fsst_key(key) {
        return Err(TreeError::CorruptedData(format!(
            "column_fsst_key invalid key ({} bytes)",
            key.len()
        )));
    }
    let seg = SegmentId::from_be_bytes(key[0..4].try_into().unwrap());
    let attr = u16::from_be_bytes([key[4], key[5]]);
    let chunk = u32::from_be_bytes(key[6..10].try_into().unwrap()) & !COLUMN_FSST_KEY_BIT;
    Ok((seg, attr, chunk))
}

// ---------------------------------------------------------------------------
