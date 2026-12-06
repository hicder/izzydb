//! Output shard for staged packed rows.

use std::fs::File;
use std::io::BufWriter;

/// Buffered output for one shard of packed row bytes during Parquet staging.
///
/// ```text
/// Shard 3, next byte offset 8192
/// ```
pub(super) struct DocShardWriter {
    /// ID recorded alongside each staged row's byte location.
    pub(super) shard_id: u32,
    /// Byte offset where the next packed row begins.
    pub(super) offset: u64,
    /// Buffered writer for this shard's packed rows.
    pub(super) writer: BufWriter<File>,
}
