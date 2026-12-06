//! Staged document encoding.

use std::fs::File;
use std::io::BufWriter;

use izzydb::codec::encode_row;
use izzydb::error::Result;
use izzydb::schema::{Attributes, CollectionSchema};

/// One shard of staged document bytes being written to disk.
pub(super) struct DocShardWriter {
    /// Shard index referenced by the `docs_idx` records.
    pub(super) shard_id: u32,
    /// Bytes written so far; the offset of the next document.
    pub(super) offset: u64,
    /// Buffered shard file.
    pub(super) writer: BufWriter<File>,
}

/// Encode one staged document: exactly the `cf_rows` payload (`encode_row`).
pub(super) fn encode_staged_doc(
    schema: &CollectionSchema,
    attrs: &Attributes,
    has_vector: bool,
) -> Result<Vec<u8>> {
    encode_row(schema, attrs, has_vector)
}
