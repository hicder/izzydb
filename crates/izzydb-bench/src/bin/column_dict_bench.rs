//! Compare raw vs dictionary-encoded `cf_columns` String columns: encoded size, filter, facet,
//! `ORDER BY`, and `GROUP BY` latency across low (50), medium (5,000), and high (100,000,
//! triggering adaptive raw fallback) cardinalities.
//!
//! Run with `cargo run --release -p izzydb-bench --bin column_dict_bench [rows]`.

use std::time::Instant;

use tempfile::TempDir;

use izzydb::facet::FacetSpec;
use izzydb::{
    AggregateSpec, AttributeConfig, AttributeType, Attributes, Collection, CollectionConfig,
    Document, Filter, GroupAggregateSpec, OrderBySpec,
};

fn time_per<T>(iters: usize, mut f: impl FnMut() -> T) -> (std::time::Duration, T) {
    let mut out = f();
    let t0 = Instant::now();
    for _ in 0..iters {
        out = f();
    }
    (t0.elapsed() / iters.max(1) as u32, out)
}

fn run_case(n: usize, cardinality: usize, dictionary: bool) -> (usize, f64, f64, f64, f64) {
    let dir = TempDir::new().unwrap();
    let cfg = CollectionConfig::without_vectors()
        .with_attribute_config(
            AttributeConfig::new("cat", AttributeType::String)
                .filterable(true)
                .with_dictionary(dictionary),
        )
        .with_attribute("bucket", AttributeType::Int, true);
    let mut col = Collection::open(dir.path(), cfg).unwrap();
    let width = cardinality.to_string().len().max(1);
    let docs: Vec<Document> = (0..n)
        .map(|i| {
            let mut attrs = Attributes::new();
            attrs.insert(
                "cat".into(),
                format!("v{:0width$}", i % cardinality).into(),
            );
            attrs.insert("bucket".into(), ((i % 100) as i64).into());
            Document {
                id: i as u64 + 1,
                embedding: None,
                attributes: attrs,
            }
        })
        .collect();
    for chunk in docs.chunks(20_000) {
        col.upsert_batch(chunk).unwrap();
    }
    col.seal().unwrap();
    col.verify_invariants().unwrap();

    let mut cf_bytes = 0usize;
    let mut blocks = 0usize;
    let mut dicts = 0usize;
    col.storage()
        .visit_cf_raw("cf_columns", |k, v| {
            cf_bytes += k.len() + v.len();
            if izzydb::codec::is_column_dict_key(k) {
                dicts += 1;
            } else {
                blocks += 1;
            }
            Ok(())
        })
        .unwrap();
    let _ = (blocks, dicts);

    // Broad string range (> materialization limit) exercises the lazy ColumnBlocks residual,
    // where dictionary chunks resolve the range to a code interval once per chunk.
    let target = format!("v{:0width$}", 0);
    let filter = Filter::Gt("cat".into(), target.into());
    let (filter_lat, filter_hits) =
        time_per(20, || col.resolve_filter_doc_ids(&filter).unwrap());
    assert_eq!(filter_hits.len(), n - n.div_ceil(cardinality));

    // A selective filter (<= facet_forward_max rows) forces the forward columnar facet pass.
    let selective = Filter::Eq("bucket".into(), 7i64.into());
    let facets = [FacetSpec::terms("cat").with_limit(10)];
    let (facet_lat, facet_hits) =
        time_per(20, || col.facet(Some(&selective), &facets).unwrap());
    let _ = facet_hits;

    // Selective ORDER BY sorts in memory from ColumnReader blocks instead of postings.
    let order = [OrderBySpec::asc("cat")];
    let (order_lat, order_hits) = time_per(10, || {
        col.order_by(&order, Some(&selective), 10).unwrap()
    });
    let _ = order_hits;

    // Max(cat) forces the hash-aggregate path that reads group keys through ColumnReader.
    let group_spec = GroupAggregateSpec::new(
        vec!["bucket".into()],
        vec![AggregateSpec::max("cat"), AggregateSpec::count()],
    )
    .with_limit(10);
    let (group_lat, group_hits) = time_per(10, || col.group_by(None, &group_spec).unwrap());
    let _ = group_hits;

    (
        cf_bytes,
        filter_lat.as_secs_f64() * 1000.0,
        facet_lat.as_secs_f64() * 1000.0,
        order_lat.as_secs_f64() * 1000.0,
        group_lat.as_secs_f64() * 1000.0,
    )
}

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(120_000);
    println!(
        "{:<10} {:<6} {:>12} {:>12} {:>12} {:>12} {:>12}",
        "card", "mode", "cf_bytes", "filter_ms", "facet_ms", "order_ms", "group_ms"
    );
    println!("{}", "-".repeat(78));
    for cardinality in [50usize, 5_000, 100_000] {
        for (mode, dictionary) in [("dict", true), ("raw", false)] {
            let (bytes, filter, facet, order, group) =
                run_case(n, cardinality, dictionary);
            println!(
                "{:<10} {:<6} {:>12} {:>12.3} {:>12.3} {:>12.3} {:>12.3}",
                cardinality, mode, bytes, filter, facet, order, group
            );
        }
    }
}
