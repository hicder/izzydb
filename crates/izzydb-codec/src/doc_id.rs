
use izzydb_core::config::{
    DocId, ROW_BLOCK_SIZE,
};
use izzydb_core::error::{Result, TreeError};
use super::*;

// DocIdBlock (`cf_slabs` 0x01) and tagged `default` 0x20 id-map keys
// ---------------------------------------------------------------------------

/// Encode a 9-byte `default` CF id-map key: `ID_MAP_TAG || doc_id (u64 BE)`.
#[inline]
pub fn id_map_key(doc_id: DocId) -> [u8; 9] {
    let d = doc_id.to_be_bytes();
    [ID_MAP_TAG, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]
}

/// Decode a `default` CF id-map key into its [`DocId`].
#[inline]
pub fn decode_id_map_key(bytes: &[u8]) -> Result<DocId> {
    if bytes.len() != 9 {
        return Err(TreeError::CorruptedData(format!(
            "default 0x20 id_map key expected 9 bytes, got {}",
            bytes.len()
        )));
    }
    if bytes[0] != ID_MAP_TAG {
        return Err(TreeError::CorruptedData(format!(
            "default 0x20 id_map key expected tag {ID_MAP_TAG:#04x}, got {:#04x}",
            bytes[0]
        )));
    }
    Ok(DocId::from_be_bytes(bytes[1..9].try_into().unwrap()))
}

pub fn encode_doc_id_block(ids: &[DocId; ROW_BLOCK_SIZE]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(DOC_ID_BLOCK_BYTES);
    #[cfg(target_endian = "little")]
    {
        buf.extend_from_slice(bytemuck::cast_slice(ids));
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &id in ids {
            buf.extend_from_slice(&id.to_le_bytes());
        }
    }
    buf
}

pub fn decode_doc_id_block(bytes: &[u8]) -> Result<Box<[DocId; ROW_BLOCK_SIZE]>> {
    if bytes.len() != DOC_ID_BLOCK_BYTES {
        return Err(TreeError::CorruptedData(format!(
            "DocIdBlock expected {DOC_ID_BLOCK_BYTES} bytes, got {}",
            bytes.len()
        )));
    }
    let mut out = Box::new([0u64; ROW_BLOCK_SIZE]);
    #[cfg(target_endian = "little")]
    if let Ok(src) = bytemuck::try_cast_slice::<u8, u64>(bytes) {
        out.copy_from_slice(src);
        return Ok(out);
    }
    for (dst, &chunk) in out.iter_mut().zip(bytes.as_chunks::<8>().0) {
        *dst = u64::from_le_bytes(chunk);
    }
    Ok(out)
}

