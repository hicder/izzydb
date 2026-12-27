use izzydb_core::config::ROW_BLOCK_SIZE;

/// Reserved `type_tag` tracking non-null attribute presence for `IsNull` / `IsNotNull`.
pub const TAG_PRESENT: u8 = 0x00;
pub const TAG_BOOL: u8 = 0x01;
pub const TAG_INT: u8 = 0x02;
pub const TAG_UINT: u8 = 0x03;
pub const TAG_FLOAT: u8 = 0x04;
pub const TAG_STRING: u8 = 0x05;

// `default` CF keyspace tags.
pub const INTERNAL_NODE_TAG: u8 = 0x02;
pub const NODE_SUMMARY_TAG: u8 = 0x03;
pub const FTS_DOC_LEN_TAG: u8 = 0x05;
pub const ATTR_COUNT_TAG: u8 = 0x06;
pub const SEG_DELETES_TAG: u8 = 0x10;
pub const SEG_META_TAG: u8 = 0x11;
pub const ZONE_TAG: u8 = 0x12;
/// `default` CF id-map keyspace (`0x20 || doc_id BE`).
pub const ID_MAP_TAG: u8 = 0x20;
/// `default` CF FTS term keyspace (`0x21 || attr_id BE || token_utf8`).
pub const FTS_TERM_TAG: u8 = 0x21;

// `cf_slabs` CF keyspace tags (leading byte of 9-byte keys).
pub const SLAB_DOC_IDS_TAG: u8 = 0x01;
pub const SLAB_VECTOR_CHUNKS_TAG: u8 = 0x02;
pub const SLAB_OPEN_VECTORS_TAG: u8 = 0x03;
/// Sealed-segment 4-bit RaBitQ chunk slabs (`0x04 || seg BE || chunk BE`).
pub const SLAB_RABITQ_CODES_TAG: u8 = 0x04;

// `cf_records` CF keyspace tags.
/// Row keys (`0x01 || seg BE || local BE`).
pub const REC_ROW_TAG: u8 = 0x01;
/// Bit-sliced index plane keys (`0x02 || seg BE || attr_id BE || chunk BE || plane`).
pub const REC_BSI_TAG: u8 = 0x02;
/// FTS position blocks (`0x03 || term_id BE || seg BE || block BE`).
pub const REC_FTS_POS_TAG: u8 = 0x03;

// `cf_postings` CF keyspace tags.
/// Attribute postings (`0x01 || attr_id BE || type_tag || encoded_val || seg BE`).
pub const POSTING_ATTR_TAG: u8 = 0x01;
/// FTS skip/posting chunks (`0x02 || term_id BE || seg BE || chunk BE`).
pub const POSTING_FTS_SKIP_TAG: u8 = 0x02;

pub(super) const ROW_FORMAT_V3: u8 = 0x03;
pub(super) const ROW_FLAG_HAS_VECTOR: u8 = 0x01;
pub(super) const ROW_HEADER_LEN: usize = 4;
pub(super) const ROW_DIR_ENTRY_LEN: usize = 8;

pub(super) const ROW_VAL_NULL: u8 = 0;
pub(super) const ROW_VAL_BOOL: u8 = 1;
pub(super) const ROW_VAL_INT: u8 = 2;
pub(super) const ROW_VAL_UINT: u8 = 3;
pub(super) const ROW_VAL_FLOAT: u8 = 4;
pub(super) const ROW_VAL_STRING: u8 = 5;
pub(super) const ROW_VAL_STRING_ARRAY: u8 = 6;
pub(super) const ROW_VAL_INT_ARRAY: u8 = 7;
pub(super) const ROW_VAL_UINT_ARRAY: u8 = 8;

pub(super) const SEG_POSTING_SPARSE: u8 = 0x00;
pub(super) const SEG_POSTING_ROARING: u8 = 0x01;
pub const SEG_POSTING_SPARSE_MAX: usize = 32;

pub const DOC_ID_BLOCK_BYTES: usize = ROW_BLOCK_SIZE * 8;
pub const MANIFEST_BYTES: usize = 32;
pub const SEGMENT_META_BYTES: usize = 44;

pub const SEG_FLAG_HAS_COLUMNS: u8 = 0x01;
pub const SEG_FLAG_HAS_VECTORS: u8 = 0x02;

/// Number of 256-row `cf_columns` blocks covered by one chunk dictionary (65,536 rows).
pub const COLUMN_DICT_CHUNK_BLOCKS: u32 = 256;
/// High-bit sentinel in the 4-byte `block` field marking a chunk dictionary key.
pub const COLUMN_DICT_KEY_BIT: u32 = 0x8000_0000;
/// Number of 256-row `cf_columns` blocks covered by one chunk FSST symbol table (65,536 rows).
pub const COLUMN_FSST_CHUNK_BLOCKS: u32 = 256;
/// Bit-30 sentinel in the 4-byte `block` field marking a chunk FSST symbol-table key.
pub const COLUMN_FSST_KEY_BIT: u32 = 0x4000_0000;

// ---------------------------------------------------------------------------
