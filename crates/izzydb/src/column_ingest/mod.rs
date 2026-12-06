//! Bulk column ingest (`column_ingest` / `publish_columns`) and in-place point column writes
//! (`set_columns` / `set_columns_batch`).
//!
//! Both paths turn their input into per-cell changes and apply them through one shared engine
//! ([`point_write`]) that stages RocksDB merge operands on `cf_rows`, `cf_columns` and
//! `cf_attr_postings` plus the derived indexes (counts, zones, `cf_bsi`, leaf summaries). Rows
//! keep their `RowId`; nothing is copied.

mod ingest;
mod point_write;

pub use ingest::*;
