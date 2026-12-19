//! Compare raw vs dictionary-encoded `cf_columns` String columns: encoded size, filter, facet,
//! `ORDER BY`, `GROUP BY`, and concurrent-read latency across low (50), medium (5,000), and high
//! (100,000, triggering adaptive raw fallback) cardinalities.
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

fn ms(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

struct CaseMetrics {
    cardinality: usize,
    dictionary: bool,
    cf_bytes: usize,
    filter_gt: f64,
    filter_eq_hit: f64,
    filter_eq_miss: f64,
    filter_in10: f64,
    filter_unsorted: f64,
    facet: f64,
    order: f64,
    group_max: f64,
    group_cat: f64,
    concurrent: f64,
    order_1200_single: f64,
    order_1200_multi: f64,
    order_8000_single: f64,
    order_8000_multi: f64,
}

fn config(dictionary: bool) -> CollectionConfig {
    CollectionConfig::without_vectors()
        .with_attribute_config(
            AttributeConfig::new("cat", AttributeType::String)
                .filterable(true)
                .with_dictionary(dictionary),
        )
        .with_attribute("bucket", AttributeType::Int, true)
}

fn build_collection(n: usize, cardinality: usize, dictionary: bool) -> (TempDir, Collection) {
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(dir.path(), config(dictionary)).unwrap();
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
    (dir, col)
}

fn measure_order_scale(rows: usize, split: bool, dictionary: bool) -> f64 {
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(dir.path(), config(dictionary)).unwrap();
    let docs: Vec<Document> = (0..rows)
        .map(|i| {
            let mut attrs = Attributes::new();
            attrs.insert("cat".into(), format!("v{:04}", i % 50).into());
            attrs.insert("bucket".into(), 0i64.into());
            Document {
                id: i as u64 + 1,
                embedding: None,
                attributes: attrs,
            }
        })
        .collect();
    if split {
        let mid = docs.len() / 2;
        col.upsert_batch(&docs[..mid]).unwrap();
        col.seal().unwrap();
        col.upsert_batch(&docs[mid..]).unwrap();
        col.seal().unwrap();
    } else {
        col.upsert_batch(&docs).unwrap();
        col.seal().unwrap();
    }
    col.verify_invariants().unwrap();
    let filter = Filter::Eq("bucket".into(), 0i64.into());
    let order = [OrderBySpec::asc("cat")];
    let (lat, hits) = time_per(10, || {
        col.order_by(&order, Some(&filter), 10).unwrap()
    });
    assert_eq!(hits.len(), 10.min(rows));
    ms(lat)
}

fn run_case(n: usize, cardinality: usize, dictionary: bool) -> CaseMetrics {
    let (_dir, mut col) = build_collection(n, cardinality, dictionary);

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
    let target = format!("v{:0width$}", 0, width = cardinality.to_string().len().max(1));
    let filter = Filter::Gt("cat".into(), target.clone().into());
    let expected_gt = n - n.div_ceil(cardinality);
    let (filter_gt, filter_hits) =
        time_per(20, || col.resolve_filter_doc_ids(&filter).unwrap());
    assert_eq!(filter_hits.len(), expected_gt);

    // Equality hit/miss and 10-value set membership.
    let hit_filter = Filter::Eq("cat".into(), target.into());
    let expected_hit = n.div_ceil(cardinality);
    let (filter_eq_hit, hits) =
        time_per(20, || col.resolve_filter_doc_ids(&hit_filter).unwrap());
    assert_eq!(hits.len(), expected_hit);
    let miss_filter = Filter::Eq("cat".into(), "no-such-cat".into());
    let (filter_eq_miss, hits) =
        time_per(20, || col.resolve_filter_doc_ids(&miss_filter).unwrap());
    assert!(hits.is_empty());
    let ten_values: Vec<izzydb::ScalarValue> = (0..10usize.min(cardinality))
        .map(|r| format!("v{r:0width$}", width = cardinality.to_string().len().max(1)).into())
        .collect();
    let in_filter = Filter::In("cat".into(), ten_values);
    let expected_in: usize = (0..10usize.min(cardinality))
        .filter(|&r| r < n)
        .map(|r| (n - 1 - r) / cardinality + 1)
        .sum();
    let (filter_in10, hits) =
        time_per(20, || col.resolve_filter_doc_ids(&in_filter).unwrap());
    assert_eq!(hits.len(), expected_in);

    // A selective filter (<= facet_forward_max rows) forces the forward columnar facet pass.
    let selective = Filter::Eq("bucket".into(), 7i64.into());
    let facets = [FacetSpec::terms("cat").with_limit(10)];
    let (facet_lat, _) = time_per(20, || col.facet(Some(&selective), &facets).unwrap());

    // Selective ORDER BY sorts in memory from ColumnReader blocks instead of postings.
    let order = [OrderBySpec::asc("cat")];
    let (order_lat, _) = time_per(10, || {
        col.order_by(&order, Some(&selective), 10).unwrap()
    });

    // MAX(cat) over a fixed-width Int key exercises dictionary-code MIN/MAX pushdown.
    let group_spec = GroupAggregateSpec::new(
        vec!["bucket".into()],
        vec![AggregateSpec::max("cat"), AggregateSpec::count()],
    )
    .with_limit(10);
    let (group_max, _) = time_per(10, || col.group_by(None, &group_spec).unwrap());

    // String group key + COUNT(*).
    let group_cat_spec =
        GroupAggregateSpec::new(vec!["cat".into()], vec![AggregateSpec::count()]).with_limit(10);
    let (group_cat, _) = time_per(10, || col.group_by(None, &group_cat_spec).unwrap());

    // Concurrent readers exercise the shared read-locked ColumnDictCache.
    let threads = 4usize;
    let per_thread = 10usize;
    let t0 = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                for _ in 0..per_thread {
                    let hits = col.resolve_filter_doc_ids(&filter).unwrap();
                    assert_eq!(hits.len(), expected_gt);
                }
            });
        }
    });
    let concurrent = t0.elapsed().as_secs_f64() * 1000.0 / (threads * per_thread) as f64;

    // Post-append unsorted dictionary: in-place update introduces a value out of sorted order
    // before the broad range filter runs again.
    col.set_columns(
        1,
        {
            let mut a = Attributes::new();
            a.insert("cat".into(), "aaa-first".into());
            a
        },
    )
    .unwrap();
    let (filter_unsorted, hits) =
        time_per(20, || col.resolve_filter_doc_ids(&filter).unwrap());
    assert_eq!(hits.len(), expected_gt);

    let order_1200_single = measure_order_scale(1_200, false, dictionary);
    let order_1200_multi = measure_order_scale(1_200, true, dictionary);
    let order_8000_single = measure_order_scale(8_000, false, dictionary);
    let order_8000_multi = measure_order_scale(8_000, true, dictionary);

    CaseMetrics {
        cardinality,
        dictionary,
        cf_bytes,
        filter_gt: ms(filter_gt),
        filter_eq_hit: ms(filter_eq_hit),
        filter_eq_miss: ms(filter_eq_miss),
        filter_in10: ms(filter_in10),
        filter_unsorted: ms(filter_unsorted),
        facet: ms(facet_lat),
        order: ms(order_lat),
        group_max: ms(group_max),
        group_cat: ms(group_cat),
        concurrent,
        order_1200_single,
        order_1200_multi,
        order_8000_single,
        order_8000_multi,
    }
}

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(120_000);
    let mut cases = Vec::new();
    for cardinality in [50usize, 5_000, 100_000] {
        for (dictionary, mode) in [(true, "dict"), (false, "raw")] {
            let m = run_case(n, cardinality, dictionary);
            println!(
                "{:<6} {:<5} bytes={} f_gt={:.3} f_eq_hit={:.3} f_eq_miss={:.3} f_in10={:.3} f_unsorted={:.3} facet={:.3} order={:.3} g_max={:.3} g_cat={:.3} conc={:.3}",
                cardinality,
                mode,
                m.cf_bytes,
                m.filter_gt,
                m.filter_eq_hit,
                m.filter_eq_miss,
                m.filter_in10,
                m.filter_unsorted,
                m.facet,
                m.order,
                m.group_max,
                m.group_cat,
                m.concurrent
            );
            cases.push(m);
        }
    }
    println!("\nORDER BY cat scale (ms):");
    println!(
        "{:<10} {:<6} {:>14} {:>14} {:>14} {:>14}",
        "card", "mode", "1200_1chunk", "1200_multi", "8000_1chunk", "8000_multi"
    );
    println!("{}", "-".repeat(78));
    for m in &cases {
        println!(
            "{:<10} {:<6} {:>14.3} {:>14.3} {:>14.3} {:>14.3}",
            m.cardinality,
            if m.dictionary { "dict" } else { "raw" },
            m.order_1200_single,
            m.order_1200_multi,
            m.order_8000_single,
            m.order_8000_multi
        );
    }
}
