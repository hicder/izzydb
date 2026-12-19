//! Chunk-scoped dictionary builder for dictionary-enabled `String` column attributes.
//!
//! Buffers one 65,536-row chunk (`256` blocks) per attribute. Rows must arrive in strictly
//! ascending `(block, slot)` order. The builder interns present strings into a chunk dictionary,
//! emits dictionary-encoded blocks with minimal per-block code widths, and transparently falls
//! back to raw inline `ColumnBlock`s when the dictionary would exceed the entry/byte limits,
//! when high cardinality makes reuse poor, or when a chunk has no present values.

use std::collections::HashMap;

use izzydb_core::config::ROW_BLOCK_SIZE;
use izzydb_core::error::{Result, TreeError};
use izzydb_core::schema::AttributeType;
use crate::codec::{RawScalar, RowFieldRef};

use super::builder::ColumnBlockBuilder;
use super::dict::{ColumnDict, MAX_DICT_BYTES, MAX_DICT_ENTRIES};
use super::encode_dict_block;

/// Buffered 256-row block while a dictionary chunk is being built.
struct BufferedBlock {
    block: u32,
    present: [u64; 4],
    present_count: u16,
    codes: [u32; ROW_BLOCK_SIZE],
}

impl BufferedBlock {
    fn new(block: u32) -> Self {
        Self {
            block,
            present: [0; 4],
            present_count: 0,
            codes: [0; ROW_BLOCK_SIZE],
        }
    }

    #[inline]
    fn is_present(&self, slot: u8) -> bool {
        let s = slot as usize;
        ((self.present[s >> 6] >> (s & 63)) & 1) != 0
    }

    fn set_code(&mut self, slot: u8, code: u32) {
        let s = slot as usize;
        let word = s >> 6;
        let bit = 1u64 << (s & 63);
        if (self.present[word] & bit) == 0 {
            self.present[word] |= bit;
            self.present_count += 1;
        }
        self.codes[s] = code;
    }
}

/// Emitted chunk dictionary and blocks: `(Some((chunk, encoded_dict)), encoded_blocks)` when
/// dictionary encoding was used, or `(None, raw_blocks)` when the chunk fell back to raw.
type FinishedDictChunk = (Option<(u32, Vec<u8>)>, Vec<(u32, Vec<u8>)>);

/// Chunk-level builder for dictionary-enabled `String` columns in `cf_columns`.
///
/// Used by segment seal, compaction, and offline bulk import so every write path produces the
/// same chunk dictionaries and adaptive raw fallback. Buffers at most one 65,536-row chunk
/// (256 blocks × 256 × `u32` codes = 256 KiB, plus up to `MAX_DICT_BYTES` of unique strings);
/// `finish_chunk` emits either `(Some((chunk, sorted_dict_blob)), encoded_blocks)` or
/// `(None, raw_blocks)`.
///
/// ```text
/// let mut builder = DictChunkColumnBuilder::new(0);
/// builder.push_row_field(0, 0, RowFieldRef::Scalar(RawScalar::Str(b"alpha")))?;
/// let (dict, blocks) = builder.finish_chunk()?;
/// ```
pub struct DictChunkColumnBuilder {
    /// Dictionary chunk index (`block >> 8`) this builder covers.
    chunk: u32,
    /// Maximum distinct dictionary entries before aborting to raw blocks.
    max_entries: usize,
    /// Maximum concatenated dictionary bytes before aborting to raw blocks.
    max_bytes: usize,
    /// Intern table from string bytes to dense code for the active dictionary.
    dict_map: HashMap<Box<[u8]>, u32>,
    /// Ordered dictionary entries indexed by dense code (original pre-sort order).
    dict_entries: Vec<Box<[u8]>>,
    /// Current sum of unique entry bytes in `dict_entries`.
    dict_bytes: usize,
    /// Buffered dictionary-coded blocks in ascending block order.
    blocks: Vec<BufferedBlock>,
    /// `true` once the dictionary has been dropped in favor of raw blocks.
    aborted_to_raw: bool,
    /// Finished raw blocks produced by abort conversion or finished raw streaming.
    raw_blocks: Vec<(u32, Vec<u8>)>,
    /// Active raw `ColumnBlockBuilder` while streaming after abort, keyed by block index.
    raw_current: Option<(u32, ColumnBlockBuilder)>,
    /// Last `(block, slot)` written, enforcing strictly ascending input order.
    last_pos: Option<(u32, u8)>,
}

impl DictChunkColumnBuilder {
    /// Create a builder for chunk `chunk` using the default dictionary limits.
    pub fn new(chunk: u32) -> Self {
        Self::with_limits(chunk, MAX_DICT_ENTRIES, MAX_DICT_BYTES)
    }

    /// Create a builder for chunk `chunk` with custom dictionary entry/byte limits.
    pub fn with_limits(chunk: u32, max_entries: usize, max_bytes: usize) -> Self {
        Self {
            chunk,
            max_entries,
            max_bytes,
            dict_map: HashMap::new(),
            dict_entries: Vec::new(),
            dict_bytes: 0,
            blocks: Vec::new(),
            aborted_to_raw: false,
            raw_blocks: Vec::new(),
            raw_current: None,
            last_pos: None,
        }
    }

    /// Chunk index (`block >> 8`) this builder emits for.
    #[inline]
    pub fn chunk(&self) -> u32 {
        self.chunk
    }

    /// Number of buffered dictionary blocks not yet finished.
    #[inline]
    pub fn buffered_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Push one row field at `(block, slot)` in strictly ascending order. `Null`/absent fields are
    /// ignored; non-null fields must be scalar strings.
    pub fn push_row_field(&mut self, block: u32, slot: u8, field: RowFieldRef<'_>) -> Result<()> {
        if field.is_null() {
            return Ok(());
        }
        match field {
            RowFieldRef::Scalar(RawScalar::Str(bytes)) => self.set_str(block, slot, bytes),
            _ => Err(TreeError::CorruptedData(
                "DictChunkColumnBuilder expected a scalar string field".into(),
            )),
        }
    }

    /// Push one present string value at `(block, slot)` in strictly ascending order.
    pub fn set_str(&mut self, block: u32, slot: u8, value: &[u8]) -> Result<()> {
        if (block >> 8) != self.chunk {
            return Err(TreeError::CorruptedData(format!(
                "DictChunkColumnBuilder block {block} does not belong to chunk {}",
                self.chunk
            )));
        }
        if let Some((lb, ls)) = self.last_pos
            && (block < lb || (block == lb && slot <= ls))
        {
            return Err(TreeError::CorruptedData(
                "DictChunkColumnBuilder rows not in ascending (block, slot) order".into(),
            ));
        }
        self.last_pos = Some((block, slot));

        if self.aborted_to_raw {
            return self.push_raw(block, slot, value);
        }

        let code = if let Some(&existing) = self.dict_map.get(value) {
            existing
        } else {
            let code = self.dict_entries.len() as u32;
            let boxed: Box<[u8]> = value.to_vec().into_boxed_slice();
            self.dict_map.insert(boxed.clone(), code);
            self.dict_entries.push(boxed);
            self.dict_bytes += value.len();
            code
        };

        if self.dict_entries.len() > self.max_entries || self.dict_bytes > self.max_bytes {
            self.abort_to_raw(block)?;
            return self.push_raw(block, slot, value);
        }

        let needs_new_block = self
            .blocks
            .last()
            .is_none_or(|last| last.block != block);
        if needs_new_block {
            if let Some(last) = self.blocks.last()
                && last.block > block
            {
                return Err(TreeError::CorruptedData(
                    "DictChunkColumnBuilder blocks out of order".into(),
                ));
            }
            self.blocks.push(BufferedBlock::new(block));
        }
        self.blocks.last_mut().unwrap().set_code(slot, code);
        Ok(())
    }

    /// Finish the buffered chunk, returning `(dictionary, blocks)` where `dictionary` is
    /// `Some((chunk, encoded_sorted_dict))` only when dictionary encoding was used.
    pub fn finish_chunk(&mut self) -> Result<FinishedDictChunk> {
        if self.aborted_to_raw {
            self.flush_raw_current();
            self.last_pos = None;
            return Ok((None, std::mem::take(&mut self.raw_blocks)));
        }
        if self.blocks.is_empty() {
            self.last_pos = None;
            return Ok((None, Vec::new()));
        }
        let total_present: usize = self
            .blocks
            .iter()
            .map(|b| b.present_count as usize)
            .sum();
        if total_present == 0 {
            self.blocks.clear();
            self.reset_dict();
            self.last_pos = None;
            return Ok((None, Vec::new()));
        }
        let dict_len = self.dict_entries.len();
        if dict_len > 16 && dict_len * 2 > total_present {
            let raw_blocks = self.convert_all_to_raw()?;
            self.reset_dict();
            self.last_pos = None;
            return Ok((None, raw_blocks));
        }

        let mut order: Vec<usize> = (0..dict_len).collect();
        order.sort_unstable_by(|&a, &b| self.dict_entries[a].cmp(&self.dict_entries[b]));
        let mut remap = vec![0u32; dict_len];
        let mut sorted_entries: Vec<&[u8]> = Vec::with_capacity(dict_len);
        for (new_code, &old_code) in order.iter().enumerate() {
            remap[old_code] = new_code as u32;
            sorted_entries.push(&self.dict_entries[old_code][..]);
        }
        let dict = ColumnDict::from_sorted_entries(sorted_entries)?;
        let dict_blob = dict.encode();

        let mut out_blocks = Vec::with_capacity(self.blocks.len());
        for buffered in self.blocks.drain(..) {
            let mut codes = [0u32; ROW_BLOCK_SIZE];
            for (slot, dst) in codes.iter_mut().enumerate() {
                if buffered.is_present(slot as u8) {
                    let old_code = buffered.codes[slot] as usize;
                    let new_code = *remap.get(old_code).ok_or_else(|| {
                        TreeError::CorruptedData(
                            "DictChunkColumnBuilder block code out of dictionary range".into(),
                        )
                    })?;
                    *dst = new_code;
                }
            }
            let bytes = encode_dict_block(buffered.present, buffered.present_count, &codes);
            out_blocks.push((buffered.block, bytes));
        }
        self.reset_dict();
        self.last_pos = None;
        Ok((Some((self.chunk, dict_blob)), out_blocks))
    }

    fn abort_to_raw(&mut self, current_block: u32) -> Result<()> {
        let mut raw_blocks = Vec::with_capacity(self.blocks.len());
        let mut raw_current = None;
        for buffered in self.blocks.drain(..) {
            let builder = Self::raw_builder_from_block(&self.dict_entries, &buffered)?;
            if buffered.block == current_block {
                raw_current = Some((buffered.block, builder));
            } else if builder.present_count() > 0 {
                raw_blocks.push((buffered.block, builder.encode()));
            }
        }
        self.raw_blocks = raw_blocks;
        self.raw_current = raw_current;
        self.dict_map.clear();
        self.dict_entries.clear();
        self.dict_bytes = 0;
        self.aborted_to_raw = true;
        Ok(())
    }

    fn convert_all_to_raw(&mut self) -> Result<Vec<(u32, Vec<u8>)>> {
        let mut out = Vec::with_capacity(self.blocks.len());
        for buffered in self.blocks.drain(..) {
            let builder = Self::raw_builder_from_block(&self.dict_entries, &buffered)?;
            if builder.present_count() > 0 {
                out.push((buffered.block, builder.encode()));
            }
        }
        Ok(out)
    }

    fn raw_builder_from_block(
        entries: &[Box<[u8]>],
        block: &BufferedBlock,
    ) -> Result<ColumnBlockBuilder> {
        let mut builder = ColumnBlockBuilder::new(AttributeType::String);
        for slot in 0..ROW_BLOCK_SIZE {
            if block.is_present(slot as u8) {
                let code = block.codes[slot] as usize;
                let value = entries.get(code).ok_or_else(|| {
                    TreeError::CorruptedData(
                        "DictChunkColumnBuilder block code out of dictionary range".into(),
                    )
                })?;
                builder.set_row_field(
                    slot as u8,
                    RowFieldRef::Scalar(RawScalar::Str(value)),
                )?;
            }
        }
        Ok(builder)
    }

    fn push_raw(&mut self, block: u32, slot: u8, value: &[u8]) -> Result<()> {
        if let Some((cur_block, mut builder)) = self.raw_current.take() {
            if cur_block == block {
                builder.set_row_field(slot, RowFieldRef::Scalar(RawScalar::Str(value)))?;
                self.raw_current = Some((cur_block, builder));
                return Ok(());
            }
            if block < cur_block {
                return Err(TreeError::CorruptedData(
                    "DictChunkColumnBuilder raw blocks out of order".into(),
                ));
            }
            if builder.present_count() > 0 {
                self.raw_blocks.push((cur_block, builder.encode()));
            }
        }
        let mut builder = ColumnBlockBuilder::new(AttributeType::String);
        builder.set_row_field(slot, RowFieldRef::Scalar(RawScalar::Str(value)))?;
        self.raw_current = Some((block, builder));
        Ok(())
    }

    fn flush_raw_current(&mut self) {
        if let Some((block, builder)) = self.raw_current.take()
            && builder.present_count() > 0
        {
            self.raw_blocks.push((block, builder.encode()));
        }
    }

    fn reset_dict(&mut self) {
        self.dict_map.clear();
        self.dict_entries.clear();
        self.dict_bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use izzydb_core::schema::AttributeValue;
    use crate::column::{ColumnBlockView, CmpOp};

    fn decode_block(
        bytes: &[u8],
        dict: Option<&ColumnDict>,
    ) -> Vec<Option<String>> {
        let view = ColumnBlockView::parse(bytes).unwrap();
        (0..256u16)
            .map(|s| {
                if !view.is_present(s as u8) {
                    None
                } else {
                    let v = view
                        .decode_attr_value_with_dict(s as u8, dict)
                        .unwrap();
                    match v {
                        AttributeValue::String(st) => Some(st),
                        other => panic!("unexpected {other:?}"),
                    }
                }
            })
            .collect()
    }

    #[test]
    fn builder_emits_width_zero_all_present_and_empty_blocks() {
        let mut b = DictChunkColumnBuilder::new(0);
        for slot in 0..256u16 {
            b.set_str(0, slot as u8, b"same").unwrap();
        }
        let (dict, blocks) = b.finish_chunk().unwrap();
        let (chunk, dict_bytes) = dict.unwrap();
        assert_eq!(chunk, 0);
        let parsed = ColumnDict::parse(&dict_bytes).unwrap();
        assert!(parsed.is_sorted());
        assert_eq!(blocks.len(), 1);
        let view = ColumnBlockView::parse(&blocks[0].1).unwrap();
        assert!(view.is_dict());
        assert_eq!(view.width, 0);
        assert_eq!(view.flags & crate::column::COL_FLAG_ALL_PRESENT, 1);
        assert_eq!(
            blocks[0].1.len(),
            8 + 4,
            "ALL_PRESENT width-0 block is header + 4-byte constant code"
        );
        for slot in 0..256u16 {
            assert_eq!(view.get_dict_code(slot as u8), Some(0));
        }
        assert_eq!(
            view.decode_attr_value_with_dict(5, Some(&parsed)).unwrap(),
            AttributeValue::String("same".into())
        );

        // Empty encoded block round-trips with width 0 and no payload.
        let empty = encode_dict_block([0; 4], 0, &[0; ROW_BLOCK_SIZE]);
        let ev = ColumnBlockView::parse(&empty).unwrap();
        assert!(ev.is_dict());
        assert_eq!(ev.width, 0);
        assert_eq!(ev.present_count, 0);
        assert_eq!(ev.get_str_with_dict(0, None).unwrap(), None);
        assert_eq!(ev.decode_attr_value_with_dict(0, None).unwrap(), AttributeValue::Null);
    }

    #[test]
    fn builder_width_transitions_and_partial_blocks() {
        // 100 distinct values across 256 rows -> reuse ratio passes, max code 99 => width 1.
        let mut b = DictChunkColumnBuilder::new(0);
        let values: Vec<String> = (0..100).map(|i| format!("v{i:03}")).collect();
        for slot in 0..256u16 {
            if slot % 4 == 0 {
                continue; // sparse partial block
            }
            b.set_str(0, slot as u8, values[(slot as usize) % values.len()].as_bytes())
                .unwrap();
        }
        let (dict, blocks) = b.finish_chunk().unwrap();
        let (_, dict_bytes) = dict.unwrap();
        let parsed = ColumnDict::parse(&dict_bytes).unwrap();
        // 75 of the 100 values occur because slots divisible by 4 are absent.
        assert_eq!(parsed.len(), 75);
        let view = ColumnBlockView::parse(&blocks[0].1).unwrap();
        assert!(view.is_dict());
        assert_eq!(view.width, 1);
        assert_eq!(view.present_count, 192);
        assert_eq!(view.flags & crate::column::COL_FLAG_ALL_PRESENT, 0);
        let decoded = decode_block(&blocks[0].1, Some(&parsed));
        for slot in 0..256u16 {
            if slot % 4 == 0 {
                assert_eq!(decoded[slot as usize], None);
            } else {
                assert_eq!(
                    decoded[slot as usize].as_deref(),
                    Some(values[(slot as usize) % values.len()].as_str())
                );
            }
        }
        for slot in 0..256u16 {
            if let Some(code) = view.get_dict_code(slot as u8) {
                assert_eq!(
                    parsed.get(code).unwrap(),
                    values[(slot as usize) % values.len()].as_bytes()
                );
            }
        }

        // 400 distinct values over 1,000 present rows -> reuse 2.5x passes, max code 399 => width 2.
        let mut b2 = DictChunkColumnBuilder::new(1);
        let values2: Vec<String> = (0..400).map(|i| format!("w{i:04}")).collect();
        let mut set = 0usize;
        'outer: for block in 256..260u32 {
            for slot in 0..256u16 {
                let idx = set % values2.len();
                b2.set_str(block, slot as u8, values2[idx].as_bytes()).unwrap();
                set += 1;
                if set == 1000 {
                    break 'outer;
                }
            }
        }
        let (dict2, blocks2) = b2.finish_chunk().unwrap();
        let (chunk2, dict_bytes2) = dict2.unwrap();
        assert_eq!(chunk2, 1);
        let parsed2 = ColumnDict::parse(&dict_bytes2).unwrap();
        assert_eq!(parsed2.len(), 400);
        assert_eq!(blocks2.len(), 4);
        assert_eq!(ColumnBlockView::parse(&blocks2[0].1).unwrap().width, 1);
        assert!(
            blocks2
                .iter()
                .any(|(_, b)| ColumnBlockView::parse(b).unwrap().width == 2)
        );

        // Width 4 round-trip via direct encoder (codes > u16::MAX).
        let mut codes = [0u32; ROW_BLOCK_SIZE];
        let mut present = [0u64; 4];
        present[0] = 0b1011;
        codes[0] = 70_000;
        codes[1] = 1;
        codes[3] = 100_000;
        let bytes = encode_dict_block(present, 3, &codes);
        let view = ColumnBlockView::parse(&bytes).unwrap();
        assert_eq!(view.width, 4);
        assert!(view.is_dict());
        assert_eq!(view.get_dict_code(0), Some(70_000));
        assert_eq!(view.get_dict_code(1), Some(1));
        assert_eq!(view.get_dict_code(2), None);
        assert_eq!(view.get_dict_code(3), Some(100_000));
    }

    #[test]
    fn builder_adaptive_raw_fallback_and_abort_mid_block() {
        // Reuse ratio fallback: 30 unique values across 30 rows (>16 distinct, reuse < 2x).
        let mut b = DictChunkColumnBuilder::new(0);
        for slot in 0..30u16 {
            b.set_str(0, slot as u8, format!("u{slot}").as_bytes()).unwrap();
        }
        let (dict, blocks) = b.finish_chunk().unwrap();
        assert!(dict.is_none());
        assert_eq!(blocks.len(), 1);
        let view = ColumnBlockView::parse(&blocks[0].1).unwrap();
        assert!(!view.is_dict());
        let decoded = decode_block(&blocks[0].1, None);
        for slot in 0..30u16 {
            assert_eq!(decoded[slot as usize].as_deref(), Some(format!("u{slot}").as_str()));
        }
    }

    #[test]
    fn builder_abort_mid_block_and_chunk_mismatch() {
        let mut b = DictChunkColumnBuilder::with_limits(0, 2, 1024 * 1024);
        b.set_str(0, 1, b"a").unwrap();
        b.set_str(0, 5, b"b").unwrap();
        b.set_str(0, 7, b"c").unwrap(); // abort mid-block
        b.set_str(0, 9, b"a").unwrap();
        let (dict, blocks) = b.finish_chunk().unwrap();
        assert!(dict.is_none());
        assert_eq!(blocks.len(), 1);
        let view = ColumnBlockView::parse(&blocks[0].1).unwrap();
        assert!(!view.is_dict());
        let decoded = decode_block(&blocks[0].1, None);
        assert_eq!(decoded[1].as_deref(), Some("a"));
        assert_eq!(decoded[5].as_deref(), Some("b"));
        assert_eq!(decoded[7].as_deref(), Some("c"));
        assert_eq!(decoded[9].as_deref(), Some("a"));
        assert_eq!(decoded[0], None);

        // Byte-limit abort on the very first row starts raw streaming immediately.
        let mut b2 = DictChunkColumnBuilder::with_limits(0, 10, 2);
        assert!(b2.set_str(0, 0, b"long").is_ok());
        let (dict, blocks) = b2.finish_chunk().unwrap();
        assert!(dict.is_none());
        let decoded = decode_block(&blocks[0].1, None);
        assert_eq!(decoded[0].as_deref(), Some("long"));

        // Wrong chunk rejected.
        let mut b3 = DictChunkColumnBuilder::new(0);
        assert!(b3.set_str(256, 0, b"x").is_err());
        // Non-ascending (block, slot) rejected.
        let mut b4 = DictChunkColumnBuilder::new(0);
        b4.set_str(0, 5, b"x").unwrap();
        assert!(b4.set_str(0, 5, b"y").is_err());
        assert!(b4.set_str(0, 4, b"y").is_err());
    }

    #[test]
    fn builder_unsorted_dictionary_ranges_and_raw_roundtrip() {
        // Build a sorted dictionary then append out of order to exercise unsorted lookups.
        let mut dict = ColumnDict::from_sorted_entries(["alpha", "beta", "gamma"]).unwrap();
        assert_eq!(dict.range_bounds(CmpOp::Gte, b"beta"), Some(1..3));
        let code = dict.append(b"aaa").unwrap();
        assert_eq!(code, 3);
        assert!(!dict.is_sorted());
        assert_eq!(dict.range_bounds(CmpOp::Gte, b"beta"), None);
        assert_eq!(dict.find_eq(b"aaa"), Some(3));
        assert_eq!(dict.get(3), Some(b"aaa".as_slice()));
        assert!(dict.find_eq(b"zzz").is_none());

    }
}
