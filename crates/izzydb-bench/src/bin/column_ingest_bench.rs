//! Benchmark merge-operator whole-column ingest: build throughput, atomic publish latency, and
//! filter-query latency before and after a full RocksDB compaction folds the merge operands.
//!
//! Usage: `cargo run --release -p izzydb-bench --bin column_ingest_bench -- [n_docs]`

use std::time::Instant;

use tempfile::TempDir;

use izzydb::{
    AttributeType, AttributeValue, Attributes, Collection, CollectionConfig,
    ColumnDuplicatePolicy, ColumnWriteMode, DocId, Document, Filter,
};

fn time_filter(col: &Collection, reps: usize) -> f64 {
    let filter = Filter::Gte("popularity".into(), 9_000i64.into());
    let t = Instant::now();
    let mut hits = 0usize;
    for _ in 0..reps {
        hits += col.resolve_filter_doc_ids(&filter).unwrap().len();
    }
    std::hint::black_box(hits);
    t.elapsed().as_secs_f64() * 1000.0 / reps as f64
}

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(500_000);

    let mut cfg =
        CollectionConfig::without_vectors().with_attribute("popularity", AttributeType::Int, true);
    cfg.segment.seal_rows = 65_536;

    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(dir.path(), cfg).unwrap();

    // Seed skeleton documents (no `popularity` yet), then seal so rows live in sealed segments.
    let docs: Vec<Document> = (0..n)
        .map(|i| Document {
            id: i as DocId,
            embedding: None,
            attributes: Attributes::new(),
        })
        .collect();
    for chunk in docs.chunks(50_000) {
        col.upsert_batch(chunk).unwrap();
    }
    col.seal().unwrap();

    let rows: Vec<(DocId, Vec<AttributeValue>)> = (0..n)
        .map(|i| (i as DocId, vec![AttributeValue::Int(((i * 37) % 10_000) as i64)]))
        .collect();

    let t_build = Instant::now();
    let job = col
        .column_ingest()
        .column("popularity")
        .mode(ColumnWriteMode::Replace)
        .duplicate_policy(ColumnDuplicatePolicy::LastWins)
        .from_iter(rows)
        .build()
        .unwrap();
    let build_s = t_build.elapsed().as_secs_f64();

    let t_pub = Instant::now();
    let stats = col.publish_columns(job).unwrap();
    let publish_s = t_pub.elapsed().as_secs_f64();

    let before_ms = time_filter(&col, 5);
    let t_compact = Instant::now();
    col.storage().compact_range_all().unwrap();
    let compact_s = t_compact.elapsed().as_secs_f64();
    let after_ms = time_filter(&col, 5);

    println!(
        "column_ingest_bench (n={n}): build={build_s:.3}s ({:.2}M rows/s), publish={publish_s:.3}s \
         ({:.2}M cells/s, cells_changed={}, leaves_marked={}), filter before compaction={before_ms:.2}ms, \
         compaction={compact_s:.2}s, filter after compaction={after_ms:.2}ms",
        (n as f64 / 1e6) / build_s,
        (stats.cells_changed as f64 / 1e6) / publish_s,
        stats.cells_changed,
        stats.leaves_marked,
    );
}
