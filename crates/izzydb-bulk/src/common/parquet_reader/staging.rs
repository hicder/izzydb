//! Staged document encoding.

use std::fs::File;
use std::io::BufWriter;


use izzydb::error::Result;
use izzydb::schema::{Attributes, CollectionSchema};
use izzydb::codec::encode_row;



pub(super) struct DocShardWriter {
    pub(super) shard_id: u32,
    pub(super) offset: u64,
    pub(super) writer: BufWriter<File>,
}

/// Encode staged document bytes: the exact `cf_records 0x01` payload (`encode_row` with every
/// attribute included).
pub(crate) fn encode_staged_doc(
    schema: &CollectionSchema,
    attrs: &Attributes,
    has_vector: bool,
) -> Result<Vec<u8>> {
    encode_row(schema, attrs, has_vector)
}

/// Staged document bytes are exactly the `cf_records 0x01` payload.
#[inline]
pub fn decode_staged_doc(bytes: &[u8]) -> &[u8] {
    bytes
}
