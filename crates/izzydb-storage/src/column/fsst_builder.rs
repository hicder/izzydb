//! Chunk-scoped FSST builder for FSST-enabled `String` column attributes.
//!
//! Buffers one 65,536-row chunk (`256` blocks) per attribute in strictly ascending
//! `(block, slot)` order, trains a [`ColumnFsstTable`] on a strided sample, and emits
//! FSST-compressed blocks plus the table only when the chunk compresses well enough;
//! otherwise it transparently falls back to raw inline `ColumnBlock`s. When the buffered
//! raw bytes exceed a cap (very large string values), the decision is made eagerly on
//! what is buffered and the rest of the chunk streams through the trained table (or a
//! raw builder) with constant memory.

use crate::codec::{RawScalar, RowFieldRef};
use izzydb_core::config::ROW_BLOCK_SIZE;
use izzydb_core::error::{Result, TreeError};
use izzydb_core::schema::AttributeType;

use super::DictChunkColumnBuilder;
use super::builder::ColumnBlockBuilder;
use super::fsst::ColumnFsstTable;
use super::view::ColumnBlockView;
use super::{COL_FLAG_ALL_PRESENT, COL_FLAG_FSST, COL_HEADER_LEN, COLUMN_BLOCK_VERSION};

/// Minimum total raw string bytes in a chunk before FSST is attempted.
pub const MIN_FSST_RAW_BYTES: usize = 4 * 1024;
/// Maximum allowed `compressed / raw` ratio for a chunk to emit FSST blocks (≥15% savings).
pub const MIN_FSST_SAVINGS_RATIO: f64 = 0.85;
/// Maximum raw string bytes buffered before the FSST-vs-raw decision is forced.
pub const MAX_FSST_CHUNK_BUFFER_BYTES: usize = 16 * 1024 * 1024;
/// Maximum sample bytes used to train a chunk table.
pub const FSST_SAMPLE_BYTES: usize = 32 * 1024;

/// Emitted chunk FSST table and blocks: `(Some((chunk, encoded_table)), fsst_blocks)` when
/// FSST encoding was used, or `(None, raw_blocks)` on adaptive raw fallback.
type FinishedFsstChunk = (Option<(u32, Vec<u8>)>, Vec<(u32, Vec<u8>)>);
/// Encoded `(block, bytes)` pairs in ascending block order.
type EncodedBlocks = Vec<(u32, Vec<u8>)>;

/// Streaming decision for an in-progress chunk.
enum FsstDecision {
    /// Still buffering raw blocks; no decision yet.
    Undecided,
    /// Decided raw: stream remaining blocks through raw builders.
    Raw,
    /// Decided FSST: stream remaining blocks through the trained table.
    Fsst(Box<ColumnFsstTable>),
}

/// Chunk-level builder for FSST-enabled `String` columns in `cf_columns`.
///
/// Used by segment seal, compaction, and offline bulk import so every write path produces
/// the same chunk tables and adaptive raw fallback. At most one chunk of raw blocks is
/// buffered (bounded by `max_buffer_bytes` of string data, after which the builder
/// decides eagerly and streams).
///
/// ```text
/// let mut builder = FsstChunkColumnBuilder::new(0);
/// builder.set_str(0, 0, b"https://example.com/a/b/c")?;
/// let (table, blocks) = builder.finish_chunk()?;
/// ```
pub struct FsstChunkColumnBuilder {
    /// Dictionary chunk index (`block >> 8`) this builder covers.
    chunk: u32,
    /// Minimum raw bytes before FSST is attempted.
    min_raw_bytes: usize,
    /// Maximum compressed/raw ratio accepted for FSST.
    min_savings_ratio: f64,
    /// Raw string bytes at which the decision is forced.
    max_buffer_bytes: usize,
    /// Maximum training sample bytes.
    sample_bytes: usize,
    /// Current streaming decision.
    decision: FsstDecision,
    /// Buffered raw encoded blocks while undecided.
    buffered_blocks: Vec<(u32, Vec<u8>)>,
    /// Sum of present string lengths in buffered + current blocks (undecided phase).
    buffered_raw_bytes: usize,
    /// Current block builder, keyed by block index.
    current: Option<(u32, ColumnBlockBuilder)>,
    /// Finished encoded blocks produced after an eager decision.
    finished_blocks: Vec<(u32, Vec<u8>)>,
    /// Reusable per-slot compression scratch, shared across blocks and decisions.
    scratch: Vec<u8>,
    /// Last `(block, slot)` written, enforcing strictly ascending input order.
    last_pos: Option<(u32, u8)>,
}

impl FsstChunkColumnBuilder {
    /// Create a builder for chunk `chunk` using the default limits.
    pub fn new(chunk: u32) -> Self {
        Self::with_limits(
            chunk,
            MIN_FSST_RAW_BYTES,
            MIN_FSST_SAVINGS_RATIO,
            MAX_FSST_CHUNK_BUFFER_BYTES,
            FSST_SAMPLE_BYTES,
        )
    }

    /// Create a builder with custom limits (used by tests to force eager decisions).
    pub fn with_limits(
        chunk: u32,
        min_raw_bytes: usize,
        min_savings_ratio: f64,
        max_buffer_bytes: usize,
        sample_bytes: usize,
    ) -> Self {
        Self {
            chunk,
            min_raw_bytes,
            min_savings_ratio,
            max_buffer_bytes,
            sample_bytes,
            decision: FsstDecision::Undecided,
            buffered_blocks: Vec::new(),
            buffered_raw_bytes: 0,
            current: None,
            finished_blocks: Vec::new(),
            scratch: Vec::new(),
            last_pos: None,
        }
    }

    /// Chunk index (`block >> 8`) this builder emits for.
    #[inline]
    pub fn chunk(&self) -> u32 {
        self.chunk
    }

    /// Push one row field at `(block, slot)` in strictly ascending order.
    pub fn push_row_field(&mut self, block: u32, slot: u8, field: RowFieldRef<'_>) -> Result<()> {
        if field.is_null() {
            return Ok(());
        }
        match field {
            RowFieldRef::Scalar(RawScalar::Str(bytes)) => self.set_str(block, slot, bytes),
            _ => Err(TreeError::CorruptedData(
                "FsstChunkColumnBuilder expected a scalar string field".into(),
            )),
        }
    }

    /// Push one present string value at `(block, slot)` in strictly ascending order.
    pub fn set_str(&mut self, block: u32, slot: u8, value: &[u8]) -> Result<()> {
        if (block >> 8) != self.chunk {
            return Err(TreeError::CorruptedData(format!(
                "FsstChunkColumnBuilder block {block} does not belong to chunk {}",
                self.chunk
            )));
        }
        if let Some((lb, ls)) = self.last_pos
            && (block < lb || (block == lb && slot <= ls))
        {
            return Err(TreeError::CorruptedData(
                "FsstChunkColumnBuilder rows not in ascending (block, slot) order".into(),
            ));
        }
        self.last_pos = Some((block, slot));
        // Force the eager decision at a block boundary once the buffer cap is exceeded,
        // so a block is never split between the buffered and streaming phases.
        if matches!(self.decision, FsstDecision::Undecided)
            && self
                .current
                .as_ref()
                .is_some_and(|(cur_block, _)| *cur_block != block)
        {
            self.flush_current()?;
            if self.buffered_raw_bytes > self.max_buffer_bytes {
                self.decide_and_transition()?;
            }
        }
        let undecided = matches!(self.decision, FsstDecision::Undecided);
        self.push_to_current(block, slot, value)?;
        if undecided {
            self.buffered_raw_bytes += value.len();
        }
        Ok(())
    }

    /// Finish the buffered chunk, returning `(table, blocks)` where `table` is
    /// `Some((chunk, encoded_table))` only when FSST encoding was used.
    pub fn finish_chunk(&mut self) -> Result<FinishedFsstChunk> {
        match &self.decision {
            FsstDecision::Undecided => {
                self.flush_current()?;
                if self.buffered_blocks.is_empty() {
                    self.reset();
                    return Ok((None, Vec::new()));
                }
                if let Some(blocks) = self.try_decide_build_fsst_blocks()? {
                    let FsstDecision::Fsst(table) = &self.decision else {
                        unreachable!()
                    };
                    let table_bytes = table.encode();
                    self.reset();
                    Ok((Some((self.chunk, table_bytes)), blocks))
                } else {
                    let blocks = std::mem::take(&mut self.buffered_blocks);
                    self.reset();
                    Ok((None, blocks))
                }
            }
            FsstDecision::Raw => {
                self.flush_current()?;
                let blocks = std::mem::take(&mut self.finished_blocks);
                self.reset();
                Ok((None, blocks))
            }
            FsstDecision::Fsst(_) => {
                self.flush_current()?;
                let FsstDecision::Fsst(table) = &self.decision else {
                    unreachable!()
                };
                let table_bytes = table.encode();
                let blocks = std::mem::take(&mut self.finished_blocks);
                self.reset();
                Ok((Some((self.chunk, table_bytes)), blocks))
            }
        }
    }

    fn push_to_current(&mut self, block: u32, slot: u8, value: &[u8]) -> Result<()> {
        let mismatched = self
            .current
            .as_ref()
            .is_some_and(|(cur_block, _)| *cur_block != block);
        if mismatched {
            self.flush_current()?;
        }
        if self.current.is_none() {
            self.current = Some((block, ColumnBlockBuilder::new(AttributeType::String)));
        }
        let (_, builder) = self.current.as_mut().unwrap();
        builder.set_row_field(slot, RowFieldRef::Scalar(RawScalar::Str(value)))
    }

    fn flush_current(&mut self) -> Result<()> {
        let Some((block, builder)) = self.current.take() else {
            return Ok(());
        };
        if builder.present_count() == 0 {
            return Ok(());
        }
        match &self.decision {
            FsstDecision::Fsst(table) => {
                let raw = builder.encode();
                let mut scratch = std::mem::take(&mut self.scratch);
                let (bytes, _) = encode_fsst_block_from_raw(&raw, table, &mut scratch)?;
                self.scratch = scratch;
                self.finished_blocks.push((block, bytes));
            }
            FsstDecision::Undecided => {
                self.buffered_blocks.push((block, builder.encode()));
            }
            FsstDecision::Raw => {
                self.finished_blocks.push((block, builder.encode()));
            }
        }
        Ok(())
    }

    /// Train a table on the buffered blocks and, when the savings ratio passes,
    /// compress each buffered block exactly once into FSST blocks, storing the
    /// trained table in the decision. Returns `None` on raw fallback (the buffered
    /// raw blocks are kept untouched). Assumes `current` has been flushed into
    /// `buffered_blocks`.
    fn try_decide_build_fsst_blocks(&mut self) -> Result<Option<EncodedBlocks>> {
        if self.buffered_raw_bytes < self.min_raw_bytes {
            return Ok(None);
        }
        let mut views: Vec<ColumnBlockView<'_>> = Vec::with_capacity(self.buffered_blocks.len());
        for (_, raw) in &self.buffered_blocks {
            match ColumnBlockView::parse(raw) {
                Ok(view) => views.push(view),
                Err(_) => return Ok(None),
            }
        }
        let mut refs: Vec<&[u8]> = Vec::new();
        for view in &views {
            for slot in 0..ROW_BLOCK_SIZE {
                if view.is_present(slot as u8)
                    && let Some(bytes) = view.get_str(slot as u8)
                {
                    refs.push(bytes);
                }
            }
        }
        if refs.is_empty() {
            return Ok(None);
        }
        // Strided sample spread across the chunk, capped at `sample_bytes`.
        let step = (refs.len() / 1024).max(1);
        let mut sample: Vec<&[u8]> = Vec::new();
        let mut sample_bytes = 0usize;
        let mut i = 0usize;
        while i < refs.len() && sample_bytes < self.sample_bytes {
            sample.push(refs[i]);
            sample_bytes += refs[i].len();
            i += step;
        }
        let table = ColumnFsstTable::train(&sample);
        let mut fsst_blocks: Vec<(u32, Vec<u8>)> = Vec::with_capacity(self.buffered_blocks.len());
        let mut compressed_total = 0usize;
        for (blk, raw) in &self.buffered_blocks {
            let (bytes, payload) = encode_fsst_block_from_raw(raw, &table, &mut self.scratch)?;
            compressed_total += payload;
            fsst_blocks.push((*blk, bytes));
        }
        let raw_total = self.buffered_raw_bytes as f64;
        if compressed_total as f64 <= raw_total * self.min_savings_ratio {
            self.decision = FsstDecision::Fsst(Box::new(table));
            Ok(Some(fsst_blocks))
        } else {
            Ok(None)
        }
    }

    fn decide_and_transition(&mut self) -> Result<()> {
        if let Some(fsst_blocks) = self.try_decide_build_fsst_blocks()? {
            self.buffered_blocks.clear();
            self.finished_blocks = fsst_blocks;
        } else {
            self.decision = FsstDecision::Raw;
            self.finished_blocks = std::mem::take(&mut self.buffered_blocks);
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.decision = FsstDecision::Undecided;
        self.buffered_blocks.clear();
        self.buffered_raw_bytes = 0;
        self.current = None;
        self.finished_blocks.clear();
        self.scratch.clear();
        self.last_pos = None;
    }
}

/// Re-encode one raw `String` block as an FSST block under `table`, compressing each
/// present slot once into `scratch` and appending it to a single flat block buffer.
/// Returns the encoded block and its compressed payload byte count (the arena size,
/// used for the adaptive savings decision).
fn encode_fsst_block_from_raw(
    raw: &[u8],
    table: &ColumnFsstTable,
    scratch: &mut Vec<u8>,
) -> Result<(Vec<u8>, usize)> {
    let view = ColumnBlockView::parse(raw)?;
    let present = view.present_mask();
    let present_count = view.present_count;
    let all_present = present_count == ROW_BLOCK_SIZE as u16;
    let base_flags = if all_present { COL_FLAG_ALL_PRESENT } else { 0 };
    let mut buf = Vec::with_capacity(raw.len());
    buf.push(COLUMN_BLOCK_VERSION);
    buf.push(AttributeType::String.as_u8());
    buf.push(0);
    buf.push(base_flags | COL_FLAG_FSST);
    buf.extend_from_slice(&present_count.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    debug_assert_eq!(buf.len(), COL_HEADER_LEN);
    if !all_present {
        for &w in &present {
            buf.extend_from_slice(&w.to_le_bytes());
        }
    }
    let offsets_start = buf.len();
    buf.resize(offsets_start + (ROW_BLOCK_SIZE + 1) * 4, 0);
    let mut offsets = [0u32; ROW_BLOCK_SIZE + 1];
    let mut arena_len = 0u32;
    for (slot, offset_slot) in offsets.iter_mut().enumerate().take(ROW_BLOCK_SIZE) {
        *offset_slot = arena_len;
        if view.is_present(slot as u8) {
            let bytes = view.get_str(slot as u8).ok_or_else(|| {
                TreeError::CorruptedData("present raw string column slot missing bytes".into())
            })?;
            table.compress_into(bytes, scratch);
            buf.extend_from_slice(scratch);
            arena_len += scratch.len() as u32;
        }
    }
    offsets[ROW_BLOCK_SIZE] = arena_len;
    for (slot, off) in offsets.iter().enumerate() {
        let at = offsets_start + slot * 4;
        buf[at..at + 4].copy_from_slice(&off.to_le_bytes());
    }
    Ok((buf, arena_len as usize))
}

/// Result of finishing one string chunk (dictionary, FSST, or raw fallback).
///
/// ```text
/// FinishedStringChunk { dict: Some((0, dict_bytes)), fsst: None, blocks }
/// FinishedStringChunk { dict: None, fsst: Some((0, table_bytes)), blocks }
/// FinishedStringChunk { dict: None, fsst: None, blocks } // raw fallback
/// ```
pub struct FinishedStringChunk {
    /// `(chunk, encoded_dict)` when dictionary encoding was used.
    pub dict: Option<(u32, Vec<u8>)>,
    /// `(chunk, encoded_fsst_table)` when FSST encoding was used.
    pub fsst: Option<(u32, Vec<u8>)>,
    /// Encoded data blocks in ascending block order.
    pub blocks: Vec<(u32, Vec<u8>)>,
}

/// Chunk-level string builder composing dictionary and FSST encoding.
///
/// With `dictionary = true` the chunk dictionary runs first; when it falls back to raw
/// blocks (cardinality/byte caps or poor reuse) and `fsst = true`, those raw blocks are
/// re-encoded through [`FsstChunkColumnBuilder`] before raw emission. With only
/// `fsst = true`, chunks go straight to FSST.
///
/// ```text
/// let mut builder = StringChunkColumnBuilder::new(0, true, true);
/// builder.set_str(0, 0, b"alpha")?;
/// let finished = builder.finish_chunk()?;
/// ```
pub struct StringChunkColumnBuilder {
    /// Chunk index (`block >> 8`) this builder covers.
    chunk: u32,
    /// Whether dictionary encoding is attempted first.
    dictionary: bool,
    /// Whether FSST is attempted (first, or after dictionary fallback).
    fsst: bool,
    /// Active dictionary builder, when `dictionary` is set.
    dict_builder: Option<DictChunkColumnBuilder>,
    /// Active FSST builder, when `fsst` is set without `dictionary`.
    fsst_builder: Option<FsstChunkColumnBuilder>,
}

impl StringChunkColumnBuilder {
    /// Create a builder for chunk `chunk`. At least one of `dictionary`/`fsst` must be set.
    pub fn new(chunk: u32, dictionary: bool, fsst: bool) -> Self {
        Self {
            chunk,
            dictionary,
            fsst,
            dict_builder: dictionary.then(|| DictChunkColumnBuilder::new(chunk)),
            fsst_builder: (!dictionary && fsst).then(|| FsstChunkColumnBuilder::new(chunk)),
        }
    }

    /// Chunk index (`block >> 8`) this builder emits for.
    #[inline]
    pub fn chunk(&self) -> u32 {
        self.chunk
    }

    /// Push one row field at `(block, slot)` in strictly ascending order.
    pub fn push_row_field(&mut self, block: u32, slot: u8, field: RowFieldRef<'_>) -> Result<()> {
        if field.is_null() {
            return Ok(());
        }
        match field {
            RowFieldRef::Scalar(RawScalar::Str(bytes)) => self.set_str(block, slot, bytes),
            _ => Err(TreeError::CorruptedData(
                "StringChunkColumnBuilder expected a scalar string field".into(),
            )),
        }
    }

    /// Push one present string value at `(block, slot)` in strictly ascending order.
    pub fn set_str(&mut self, block: u32, slot: u8, value: &[u8]) -> Result<()> {
        if let Some(builder) = self.dict_builder.as_mut() {
            return builder.set_str(block, slot, value);
        }
        if let Some(builder) = self.fsst_builder.as_mut() {
            return builder.set_str(block, slot, value);
        }
        Err(TreeError::CorruptedData(
            "StringChunkColumnBuilder requires dictionary or fsst enabled".into(),
        ))
    }

    /// Finish the chunk, composing dictionary-first then FSST fallback when both are set.
    pub fn finish_chunk(&mut self) -> Result<FinishedStringChunk> {
        if let Some(mut dict_builder) = self.dict_builder.take() {
            let (dict_opt, blocks) = dict_builder.finish_chunk()?;
            if dict_opt.is_some() || !self.fsst {
                self.dict_builder = self
                    .dictionary
                    .then(|| DictChunkColumnBuilder::new(self.chunk));
                return Ok(FinishedStringChunk {
                    dict: dict_opt,
                    fsst: None,
                    blocks,
                });
            }
            // Dictionary fell back to raw blocks: try FSST on the same strings.
            let mut fsst_builder = FsstChunkColumnBuilder::new(self.chunk);
            for (blk, raw) in &blocks {
                let view = ColumnBlockView::parse(raw)?;
                for slot in 0..ROW_BLOCK_SIZE {
                    if view.is_present(slot as u8)
                        && let Some(bytes) = view.get_str(slot as u8)
                    {
                        fsst_builder.set_str(*blk, slot as u8, bytes)?;
                    }
                }
            }
            let (fsst_opt, fsst_blocks) = fsst_builder.finish_chunk()?;
            self.dict_builder = self
                .dictionary
                .then(|| DictChunkColumnBuilder::new(self.chunk));
            return Ok(FinishedStringChunk {
                dict: None,
                fsst: fsst_opt,
                blocks: fsst_blocks,
            });
        }
        if let Some(builder) = self.fsst_builder.as_mut() {
            let (fsst_opt, blocks) = builder.finish_chunk()?;
            return Ok(FinishedStringChunk {
                dict: None,
                fsst: fsst_opt,
                blocks,
            });
        }
        Err(TreeError::CorruptedData(
            "StringChunkColumnBuilder requires dictionary or fsst enabled".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::column::ColumnFsstTable;

    fn url(i: usize) -> String {
        format!(
            "https://example.com/users/{}/documents/report-final-{}.pdf",
            i % 97,
            i % 13
        )
    }

    #[test]
    fn fsst_builder_compresses_and_roundtrips() {
        let mut b = FsstChunkColumnBuilder::new(0);
        let mut expected: Vec<(u32, u8, String)> = Vec::new();
        let mut i = 0usize;
        for block in 0..12u32 {
            for slot in 0..256u16 {
                if slot % 17 == 0 {
                    continue;
                }
                let s = url(i);
                b.set_str(block, slot as u8, s.as_bytes()).unwrap();
                expected.push((block, slot as u8, s));
                i += 1;
            }
        }
        let (table_opt, blocks) = b.finish_chunk().unwrap();
        let (chunk, table_bytes) = table_opt.expect("FSST table expected");
        assert_eq!(chunk, 0);
        let table = ColumnFsstTable::parse(&table_bytes).unwrap();
        assert_eq!(blocks.len(), 12);
        let raw_total: usize = expected.iter().map(|(_, _, s)| s.len()).sum();
        let encoded_total: usize = blocks.iter().map(|(_, bytes)| bytes.len()).sum();
        assert!(
            encoded_total < raw_total,
            "encoded {encoded_total} should be < raw {raw_total}"
        );
        for (blk, bytes) in &blocks {
            let view = ColumnBlockView::parse(bytes).unwrap();
            assert!(view.is_fsst(), "block {blk} must be FSST-coded");
        }
        for (blk, slot, s) in &expected[..50] {
            let bytes = &blocks.iter().find(|(b, _)| b == blk).unwrap().1;
            let view = ColumnBlockView::parse(bytes).unwrap();
            let comp = view.fsst_bytes_at(*slot).expect("present fsst slot");
            let mut scratch = Vec::new();
            assert_eq!(
                table.decompress_into(comp, &mut scratch).unwrap(),
                s.as_str()
            );
        }
    }

    #[test]
    fn fsst_builder_tiny_and_incompressible_fallbacks() {
        // Tiny chunk: below MIN_FSST_RAW_BYTES -> raw, no table.
        let mut b = FsstChunkColumnBuilder::new(0);
        for slot in 0..10u16 {
            b.set_str(0, slot as u8, format!("v{slot}").as_bytes())
                .unwrap();
        }
        let (table_opt, blocks) = b.finish_chunk().unwrap();
        assert!(table_opt.is_none());
        let view = ColumnBlockView::parse(&blocks[0].1).unwrap();
        assert!(!view.is_fsst());
        assert_eq!(view.get_str(3), Some(b"v3".as_slice()));

        // Incompressible random strings -> raw fallback with no table key.
        let mut state = 0x1234_5678u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$%^&*()_+-=[]{};:,.<>?";
        let mut b = FsstChunkColumnBuilder::new(0);
        let mut i = 0usize;
        'outer: for block in 0..16u32 {
            for slot in 0..256u16 {
                let s: Vec<u8> = (0..16)
                    .map(|_| ALPHABET[(next() as usize) % ALPHABET.len()])
                    .collect();
                b.set_str(block, slot as u8, &s).unwrap();
                i += 1;
                if i >= 3000 {
                    break 'outer;
                }
            }
        }
        let (table_opt, blocks) = b.finish_chunk().unwrap();
        assert!(
            table_opt.is_none(),
            "incompressible chunk must fall back to raw"
        );
        for (_, bytes) in &blocks {
            assert!(!ColumnBlockView::parse(bytes).unwrap().is_fsst());
        }
    }

    #[test]
    fn fsst_builder_buffer_cap_streams() {
        // Force the eager decision after ~256 buffered bytes, then stream the rest.
        let mut b = FsstChunkColumnBuilder::with_limits(0, 1, 0.85, 256, 32 * 1024);
        let mut i = 0usize;
        for block in 0..8u32 {
            for slot in 0..256u16 {
                b.set_str(block, slot as u8, url(i).as_bytes()).unwrap();
                i += 1;
            }
        }
        let (table_opt, blocks) = b.finish_chunk().unwrap();
        let (_, table_bytes) = table_opt.expect("streamed FSST table expected");
        let table = ColumnFsstTable::parse(&table_bytes).unwrap();
        assert_eq!(blocks.len(), 8);
        for (blk, bytes) in &blocks {
            let view = ColumnBlockView::parse(bytes).unwrap();
            assert!(view.is_fsst(), "streamed block {blk} must be FSST-coded");
            for slot in 0..256u16 {
                let comp = view.fsst_bytes_at(slot as u8).unwrap();
                assert_eq!(
                    table.decompress_string(comp).unwrap(),
                    url((*blk as usize) * 256 + slot as usize)
                );
            }
        }
    }

    #[test]
    fn string_chunk_builder_dict_then_fsst_composition() {
        // Low cardinality: dictionary wins, no FSST table.
        let mut b = StringChunkColumnBuilder::new(0, true, true);
        for slot in 0..256u16 {
            let v: &[u8] = [
                b"alpha".as_slice(),
                b"beta".as_slice(),
                b"gamma".as_slice(),
                b"delta".as_slice(),
            ][slot as usize % 4];
            b.set_str(0, slot as u8, v).unwrap();
        }
        let finished = b.finish_chunk().unwrap();
        assert!(finished.dict.is_some());
        assert!(finished.fsst.is_none());

        // High cardinality but compressible: dictionary falls back, FSST takes over.
        let unique_url = |i: usize| {
            format!(
                "https://example.com/users/{i}/documents/report-final-{}.pdf",
                i % 13
            )
        };
        let mut b = StringChunkColumnBuilder::new(0, true, true);
        let mut i = 0usize;
        for block in 0..12u32 {
            for slot in 0..256u16 {
                b.set_str(block, slot as u8, unique_url(i).as_bytes())
                    .unwrap();
                i += 1;
            }
        }
        let finished = b.finish_chunk().unwrap();
        assert!(finished.dict.is_none());
        assert!(
            finished.fsst.is_some(),
            "dict fallback must hand off to FSST"
        );
        let (_, table_bytes) = finished.fsst.unwrap();
        let table = ColumnFsstTable::parse(&table_bytes).unwrap();
        for (blk, bytes) in &finished.blocks {
            let view = ColumnBlockView::parse(bytes).unwrap();
            assert!(view.is_fsst(), "block {blk} must be FSST-coded");
            let comp = view.fsst_bytes_at(0).unwrap();
            assert_eq!(
                table.decompress_string(comp).unwrap(),
                unique_url((*blk as usize) * 256)
            );
        }
    }
}
