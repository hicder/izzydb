//! Batched, `RowId`-ordered attribute readers: [`RowStoreReader`] (`cf_records 0x01`) and
//! [`ColumnReader`] (`cf_columns` for sealed segments with automatic `cf_records 0x01` fallback).

use std::ops::Range;
use std::sync::Arc;

use izzydb_core::config::{AttrId, RowId, SegmentId};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::schema::{CollectionSchema, ScalarValue};
use izzydb_storage::codec::{RowView, SEG_FLAG_HAS_COLUMNS, SegmentState};
use izzydb_storage::column::{ColumnBlockView, ColumnDict, ColumnFsstTable};
use izzydb_storage::{SegmentTableSnapshot, Storage};

use crate::columns::force_row_fallback_enabled;
use crate::planner::PlanContext;

const READER_CHUNK_SIZE: usize = 1024;

/// Batched, `RowId`-sorted attribute accessor used by ranking, `ORDER BY`, and faceting.
pub(crate) trait AttrReader {
    /// Read scalar attribute `attr` for `rows` (missing/`Null` pushed as `None`), in order.
    fn read_scalars(
        &self,
        attr: AttrId,
        rows: &[RowId],
        out: &mut Vec<Option<ScalarValue>>,
    ) -> Result<()>;

    /// Read numeric attribute `attr` as `f64` for `rows` (missing/`Null`/non-numeric as `None`), in order.
    fn read_numeric_batch(
        &self,
        attr: AttrId,
        rows: &[RowId],
        out: &mut Vec<Option<f64>>,
    ) -> Result<()>;

    /// Stream parsed [`RowView`]s for a batch of `RowId`s without cloning row payloads.
    fn read_rows(
        &self,
        rows: &[RowId],
        visit: &mut dyn FnMut(RowId, RowView<'_>) -> Result<()>,
    ) -> Result<()>;
}

/// Phase 6 `AttrReader` backed directly by `cf_records 0x01` via pinned RocksDB `multi_get`.
pub(crate) struct RowStoreReader<'a> {
    storage: &'a Storage,
}

impl<'a> RowStoreReader<'a> {
    #[inline]
    pub(crate) fn new(storage: &'a Storage) -> Self {
        Self { storage }
    }
}

impl AttrReader for RowStoreReader<'_> {
    fn read_scalars(
        &self,
        attr: AttrId,
        rows: &[RowId],
        out: &mut Vec<Option<ScalarValue>>,
    ) -> Result<()> {
        out.clear();
        out.reserve(rows.len());
        self.read_rows(rows, &mut |_, view| {
            let v = view.get_scalar(attr)?;
            out.push((!matches!(v, ScalarValue::Null)).then_some(v));
            Ok(())
        })
    }

    fn read_numeric_batch(
        &self,
        attr: AttrId,
        rows: &[RowId],
        out: &mut Vec<Option<f64>>,
    ) -> Result<()> {
        out.clear();
        out.reserve(rows.len());
        self.read_rows(rows, &mut |_, view| {
            out.push(view.get_numeric_f64(attr)?);
            Ok(())
        })
    }

    fn read_rows(
        &self,
        rows: &[RowId],
        visit: &mut dyn FnMut(RowId, RowView<'_>) -> Result<()>,
    ) -> Result<()> {
        for chunk in rows.chunks(READER_CHUNK_SIZE) {
            let slices = self.storage.multi_get_row_bytes_pinned(chunk)?;
            for (&row, opt_slice) in chunk.iter().zip(slices.iter()) {
                let slice = opt_slice.as_ref().ok_or_else(|| {
                    TreeError::InvariantViolation(format!("row {row:?} missing in cf_records 0x01"))
                })?;
                let view = RowView::parse(slice)?;
                visit(row, view)?;
            }
        }
        Ok(())
    }
}

/// Phase 7 `AttrReader`: reads sealed segments with `SEG_FLAG_HAS_COLUMNS` from `cf_columns`,
/// automatically falling back to `cf_records 0x01` for open or un-columnarized segments. It reads
/// through the query's [`PlanContext`] snapshot. RocksDB merge operands are folded
/// transparently by point reads.
///
/// ```text
/// let reader = ColumnReader::new(&ctx);
/// reader.read_scalars(price, &sorted_rows, &mut values)?;
/// ```
pub(crate) struct ColumnReader<'a> {
    /// Storage the column and row blocks are read from.
    storage: &'a Storage,
    /// Schema deciding which attributes are columnar.
    schema: &'a CollectionSchema,
    /// The query's segment snapshot, deciding which segments have columns.
    snap: Arc<SegmentTableSnapshot>,
    /// Reader for rows whose segment cannot serve the attribute from columns.
    row_fallback: RowStoreReader<'a>,
    /// Read attributes from rows even where columns exist (testing and benchmarks).
    force_rows: bool,
}

impl<'a> ColumnReader<'a> {
    /// A reader over the query's snapshot.
    pub(crate) fn new(ctx: &PlanContext<'a>) -> Self {
        Self {
            storage: ctx.storage,
            schema: ctx.schema,
            snap: Arc::clone(&ctx.snap),
            row_fallback: RowStoreReader::new(ctx.storage),
            force_rows: force_row_fallback_enabled(),
        }
    }

    #[inline]
    pub(crate) fn segment_has_columns(&self, seg: SegmentId, attr: AttrId) -> bool {
        let Some(entry) = self.schema.get_by_id(attr) else {
            return false;
        };
        if self.force_rows || !entry.is_columnar() {
            return false;
        }
        self.snap.get(seg).is_some_and(|s| {
            s.meta.state == SegmentState::Sealed && (s.meta.flags & SEG_FLAG_HAS_COLUMNS) != 0
        })
    }

    pub(crate) fn fetch_column_slices(
        &self,
        attr: AttrId,
        coords: &[(SegmentId, u32)],
    ) -> Result<Vec<Option<izzydb_storage::DBPinnableSlice<'_>>>> {
        let keys: Vec<(SegmentId, AttrId, u32)> = coords
            .iter()
            .map(|&(seg, blk)| (seg, attr, blk))
            .collect();
        self.storage.multi_get_column_blocks_pinned(&keys, true)
    }

    /// Load columnar data for sorted `rows`, grouped by `(segment, chunk)`.
    ///
    /// Each returned chunk owns its pinned block slices and the chunk dictionary, and exposes
    /// parsed [`ColumnBlockView`]s plus each block's `row_range` into `rows`. Rows belonging to
    /// non-columnar/open segments are returned separately as indices into `rows`. All block
    /// lookups for the batch are issued in one ascending `multi_get`.
    pub(crate) fn load_column_chunks(
        &self,
        attr: AttrId,
        rows: &[RowId],
    ) -> Result<(Vec<LoadedColumnChunk<'_>>, Vec<usize>)> {
        let is_dict_attr = self
            .schema
            .get_by_id(attr)
            .is_some_and(|entry| entry.dictionary);
        let is_fsst_attr = self
            .schema
            .get_by_id(attr)
            .is_some_and(|entry| entry.fsst);
        let mut specs: Vec<ChunkLoadSpec> = Vec::new();
        let mut coords: Vec<(SegmentId, u32)> = Vec::new();
        let mut fallback_indices = Vec::new();
        let mut i = 0usize;
        while i < rows.len() {
            let row = rows[i];
            if !self.segment_has_columns(row.seg(), attr) {
                fallback_indices.push(i);
                i += 1;
                continue;
            }
            let seg = row.seg();
            let chunk = row.block_idx() >> 8;
            let mut blocks: Vec<BlockLoadSpec> = Vec::new();
            while i < rows.len() {
                let current = rows[i];
                if current.seg() != seg
                    || (current.block_idx() >> 8) != chunk
                    || !self.segment_has_columns(current.seg(), attr)
                {
                    break;
                }
                let block = current.block_idx();
                let start = i;
                while i < rows.len()
                    && rows[i].seg() == seg
                    && rows[i].block_idx() == block
                {
                    i += 1;
                }
                blocks.push((block, start..i));
                coords.push((seg, block));
            }
            specs.push((seg, chunk, blocks));
        }

        let slices = self.fetch_column_slices(attr, &coords)?;
        let mut slice_iter = slices.into_iter();
        let mut chunks = Vec::with_capacity(specs.len());
        for (seg, chunk, blocks) in specs {
            let count = blocks.len();
            let chunk_slices: Vec<_> = slice_iter.by_ref().take(count).collect();
            let row_ranges: Vec<Range<usize>> =
                blocks.into_iter().map(|(_, range)| range).collect();
            let dict = if is_dict_attr {
                self.storage.get_column_dict(seg, attr, chunk)?
            } else {
                None
            };
            let fsst = if is_fsst_attr {
                self.storage.get_column_fsst(seg, attr, chunk)?
            } else {
                None
            };
            chunks.push(LoadedColumnChunk {
                dict,
                fsst,
                row_ranges,
                slices: chunk_slices,
            });
        }
        Ok((chunks, fallback_indices))
    }
}

type BlockLoadSpec = (u32, Range<usize>);
type ChunkLoadSpec = (SegmentId, u32, Vec<BlockLoadSpec>);

/// Blocks of one `(segment, chunk)` loaded for a sorted row batch.
///
/// Each block view borrows pinned RocksDB slices owned by this chunk, so callers can parse a
/// block once and dispatch its dictionary width outside the slot loop. `row_range` indexes the
/// original `rows` slice passed to [`ColumnReader::load_column_chunks`].
///
/// ```text
/// let (chunks, fallback_rows) = reader.load_column_chunks(attr, &sorted_rows)?;
/// for chunk in &chunks {
///     let views = chunk.views()?;
///     for (bi, view) in views.iter().enumerate() {
///         let rows = chunk.row_range(bi);
///         let dict = chunk.dict();
///     }
/// }
/// ```
pub(crate) struct LoadedColumnChunk<'a> {
    /// Decoded dictionary shared by dictionary-coded blocks, or `None` when absent/not requested.
    dict: Option<Arc<ColumnDict>>,
    /// Decoded FSST symbol table shared by FSST-coded blocks, or `None` when absent.
    fsst: Option<Arc<ColumnFsstTable>>,
    /// Range of input row indices for each block, in ascending block order.
    row_ranges: Vec<Range<usize>>,
    /// Pinned encoded block bytes, parallel to `row_ranges`.
    slices: Vec<Option<izzydb_storage::DBPinnableSlice<'a>>>,
}

impl LoadedColumnChunk<'_> {
    /// Chunk dictionary (possibly cached negative for all-raw chunks).
    #[inline]
    pub(crate) fn dict(&self) -> Option<&ColumnDict> {
        self.dict.as_deref()
    }

    /// Shared chunk dictionary handle.
    #[inline]
    pub(crate) fn dict_arc(&self) -> Option<&Arc<ColumnDict>> {
        self.dict.as_ref()
    }

    /// Chunk FSST symbol table (possibly cached negative for raw-fallback chunks).
    #[inline]
    pub(crate) fn fsst(&self) -> Option<&ColumnFsstTable> {
        self.fsst.as_deref()
    }


    /// Number of data blocks in this chunk.
    #[inline]
    pub(crate) fn block_count(&self) -> usize {
        self.row_ranges.len()
    }

    /// Input-row range for block position `bi`.
    #[inline]
    pub(crate) fn row_range(&self, bi: usize) -> Range<usize> {
        self.row_ranges[bi].clone()
    }

    /// Number of input rows in this chunk.
    pub(crate) fn row_count(&self) -> usize {
        self.row_ranges.iter().map(Range::len).sum()
    }

    /// Parse every block in this chunk.
    pub(crate) fn views(&self) -> Result<Vec<Option<ColumnBlockView<'_>>>> {
        self.slices
            .iter()
            .map(|slice| {
                slice
                    .as_ref()
                    .map(|slice| ColumnBlockView::parse(slice))
                    .transpose()
            })
            .collect()
    }
}

impl AttrReader for ColumnReader<'_> {
    fn read_scalars(
        &self,
        attr: AttrId,
        rows: &[RowId],
        out: &mut Vec<Option<ScalarValue>>,
    ) -> Result<()> {
        out.clear();
        if rows.is_empty() {
            return Ok(());
        }
        let (chunks, fallback_indices) = self.load_column_chunks(attr, rows)?;
        if chunks.is_empty() {
            return self.row_fallback.read_scalars(attr, rows, out);
        }
        out.resize(rows.len(), None);
        let mut scratch: Vec<u8> = Vec::new();
        for chunk in &chunks {
            let views = chunk.views()?;
            let dict = chunk.dict();
            let fsst = chunk.fsst();
            for (bi, opt_view) in views.iter().enumerate() {
                let Some(view) = *opt_view else {
                    continue;
                };
                for ri in chunk.row_range(bi) {
                    let slot = rows[ri].slot();
                    let v = if view.is_fsst() {
                        if !view.is_present(slot) {
                            ScalarValue::Null
                        } else {
                            let table = fsst.ok_or_else(|| {
                                TreeError::CorruptedData(
                                    "FSST-encoded ColumnBlock requires a ColumnFsstTable".into(),
                                )
                            })?;
                            let comp = view.fsst_bytes_at(slot).ok_or_else(|| {
                                TreeError::CorruptedData(
                                    "FSST-encoded ColumnBlock present slot missing bytes".into(),
                                )
                            })?;
                            let decoded = table.decompress_into(comp, &mut scratch)?;
                            ScalarValue::String(decoded.to_owned())
                        }
                    } else {
                        view.get_scalar_with_dict(slot, dict)?
                    };
                    if !matches!(v, ScalarValue::Null) {
                        out[ri] = Some(v);
                    }
                }
            }
        }
        if !fallback_indices.is_empty() {
            let fb_rows: Vec<RowId> = fallback_indices.iter().map(|&i| rows[i]).collect();
            let mut fb_vals = Vec::with_capacity(fb_rows.len());
            self.row_fallback.read_scalars(attr, &fb_rows, &mut fb_vals)?;
            for (idx, val) in fallback_indices.into_iter().zip(fb_vals) {
                out[idx] = val;
            }
        }
        Ok(())
    }

    fn read_numeric_batch(
        &self,
        attr: AttrId,
        rows: &[RowId],
        out: &mut Vec<Option<f64>>,
    ) -> Result<()> {
        out.clear();
        if rows.is_empty() {
            return Ok(());
        }
        let (chunks, fallback_indices) = self.load_column_chunks(attr, rows)?;
        if chunks.is_empty() {
            return self.row_fallback.read_numeric_batch(attr, rows, out);
        }
        out.resize(rows.len(), None);
        for chunk in &chunks {
            let views = chunk.views()?;
            for (bi, opt_view) in views.iter().enumerate() {
                let Some(view) = *opt_view else {
                    continue;
                };
                for ri in chunk.row_range(bi) {
                    out[ri] = view.get_numeric_f64(rows[ri].slot());
                }
            }
        }
        if !fallback_indices.is_empty() {
            let fb_rows: Vec<RowId> = fallback_indices.iter().map(|&i| rows[i]).collect();
            let mut fb_vals = Vec::with_capacity(fb_rows.len());
            self.row_fallback
                .read_numeric_batch(attr, &fb_rows, &mut fb_vals)?;
            for (idx, val) in fallback_indices.into_iter().zip(fb_vals) {
                out[idx] = val;
            }
        }
        Ok(())
    }

    fn read_rows(
        &self,
        rows: &[RowId],
        visit: &mut dyn FnMut(RowId, RowView<'_>) -> Result<()>,
    ) -> Result<()> {
        self.row_fallback.read_rows(rows, visit)
    }
}
