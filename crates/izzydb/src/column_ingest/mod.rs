//! Whole-column ingest and in-place point updates via RocksDB merge operators.
//!
//! [`Collection::column_ingest`] builds a lock-free job on `&Collection`;
//! [`Collection::publish_columns`] resolves every `DocId` against the collection as it is
//! at publish time and commits one atomic transaction that patches `cf_records 0x01`,
//! `cf_columns`, and `cf_postings 0x01` through merge operands, keeping counts, zones,
//! BSI chunks, and leaf attribute blocks consistent.

mod ingest;
mod point_write;

pub use ingest::*;
pub(crate) use point_write::*;
