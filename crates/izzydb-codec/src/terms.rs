
use izzydb_core::config::AttrId;
use izzydb_core::error::{Result, TreeError};
use roaring::RoaringBitmap;

use crate::FTS_TERM_TAG;

// ---------------------------------------------------------------------------
// Roaring & FTS term dictionary keys
// ---------------------------------------------------------------------------

pub fn encode_roaring_bitmap(bm: &RoaringBitmap) -> Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(bm.serialized_size());
    bm.serialize_into(&mut buf)
        .map_err(|e| TreeError::Storage(format!("roaring serialize error: {e}")))?;
    Ok(buf)
}

pub fn decode_roaring_bitmap(bytes: &[u8]) -> Result<RoaringBitmap> {
    RoaringBitmap::deserialize_from(bytes)
        .map_err(|e| TreeError::CorruptedData(format!("roaring deserialize error: {e}")))
}

/// Build a `default` CF 0x21 FTS term key: `FTS_TERM_TAG || attr_id (u16 BE) || token_utf8`.
#[inline]
pub fn encode_fts_term_key(attr_id: AttrId, token: &str) -> Vec<u8> {
    let tb = token.as_bytes();
    let mut key = Vec::with_capacity(3 + tb.len());
    key.push(FTS_TERM_TAG);
    key.extend_from_slice(&attr_id.to_be_bytes());
    key.extend_from_slice(tb);
    key
}

/// Decode a `default` CF 0x21 FTS term key into `(AttrId, token)`.
pub fn decode_fts_term_key(key: &[u8]) -> Result<(AttrId, String)> {
    if key.len() < 3 {
        return Err(TreeError::CorruptedData(
            "default 0x21 fts_term key too short".into(),
        ));
    }
    if key[0] != FTS_TERM_TAG {
        return Err(TreeError::CorruptedData(format!(
            "default 0x21 fts_term key expected tag {FTS_TERM_TAG:#04x}, got {:#04x}",
            key[0]
        )));
    }
    let attr_id = u16::from_be_bytes([key[1], key[2]]);
    let token = std::str::from_utf8(&key[3..])
        .map_err(|e| TreeError::CorruptedData(format!("invalid utf8 in default 0x21 fts_term key: {e}")))?
        .to_owned();
    Ok((attr_id, token))
}

