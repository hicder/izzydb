//! Compare raw vs dictionary-encoded vs FSST-compressed (including combined
//! dictionary-then-FSST `dict_fsst`) `cf_columns` String columns over
//! high-cardinality URL-like data: encoded size, seal throughput, cold/warm FSST equality
//! probes, range filter, `GROUP BY`, facet, and `ORDER BY` latency.
//!
//! Run with `cargo run --release -p izzydb-bench --bin column_fsst_bench [rows]`.

use std::time::Instant;

use tempfile::TempDir;

use izzydb::facet::FacetSpec;
use izzydb::{
    AggregateSpec, AttributeConfig, AttributeType, Attributes, Collection, CollectionConfig,
    Document, Filter, GroupAggregateSpec, OrderBySpec,
};

fn ms(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

fn time_per<T>(iters: usize, mut f: impl FnMut() -> T) -> (f64, T) {
    let mut out = f();
    let t0 = Instant::now();
    for _ in 0..iters {
        out = f();
    }
    (ms(t0.elapsed() / iters.max(1) as u32), out)
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Raw,
    Dict,
    Fsst,
    DictFsst,
}

impl Mode {
    fn label(self) -> &'static str {
        match self {
            Mode::Raw => "raw",
            Mode::Dict => "dict",
            Mode::Fsst => "fsst",
            Mode::DictFsst => "dict_fsst",
        }
    }
}

fn config(mode: Mode) -> CollectionConfig {
    let mut attr = AttributeConfig::new("page_url", AttributeType::String).filterable(true);
    attr = match mode {
        Mode::Raw => attr,
        Mode::Dict => attr.with_dictionary(true),
        Mode::Fsst => attr.with_fsst(true),
        Mode::DictFsst => attr.with_dictionary(true).with_fsst(true),
    };
    CollectionConfig::without_vectors()
        .with_attribute_config(attr)
        .with_attribute("bucket", AttributeType::Int, true)
}

fn page_url(i: usize) -> String {
    format!(
        "https://example.com/users/{i}/documents/report-final-{}.pdf?session={}",
        i % 29,
        i % 7
    )
}

fn build_collection(n: usize, mode: Mode) -> (TempDir, Collection, f64) {
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(dir.path(), config(mode)).unwrap();
    let docs: Vec<Document> = (0..n)
        .map(|i| {
            let mut attrs = Attributes::new();
            attrs.insert("page_url".into(), page_url(i).into());
            attrs.insert("bucket".into(), ((i % 100) as i64).into());
            Document {
                id: i as u64 + 1,
                embedding: None,
                attributes: attrs,
            }
        })
        .collect();
    let t0 = Instant::now();
    for chunk in docs.chunks(20_000) {
        col.upsert_batch(chunk).unwrap();
    }
    col.seal().unwrap();
    let build_ms = ms(t0.elapsed());
    col.verify_invariants().unwrap();
    (dir, col, build_ms)
}

fn run_case(n: usize, mode: Mode) -> (f64, usize, f64, f64, f64, f64, f64, f64, f64, f64, f64) {
    let (dir, col, build_ms) = build_collection(n, mode);

    let mut cf_bytes = 0usize;
    col.storage()
        .visit_cf_raw("cf_columns", |k, v| {
            cf_bytes += k.len() + v.len();
            Ok(())
        })
        .unwrap();

    let hit_url = page_url(n / 3);
    let eq_hit_filter = Filter::Eq("page_url".into(), hit_url.clone().into());
    let (eq_hit, hits) = time_per(20, || col.resolve_filter_doc_ids(&eq_hit_filter).unwrap());
    assert_eq!(hits.len(), 1);

    // Cold read: reopen so in-memory FSST/dict caches are empty, time the first probe.
    drop(col);
    let col = Collection::open(dir.path(), config(mode)).unwrap();
    let miss_filter = Filter::Eq(
        "page_url".into(),
        "https://never-seen.example.com/x/y".into(),
    );
    let t0 = Instant::now();
    let cold_hits = col.resolve_filter_doc_ids(&miss_filter).unwrap();
    let eq_miss_cold = ms(t0.elapsed());
    assert!(cold_hits.is_empty());
    let (eq_miss, _) = time_per(20, || col.resolve_filter_doc_ids(&miss_filter).unwrap());

    let in_filter = Filter::In(
        "page_url".into(),
        (0..10).map(|r| page_url(r * 997 % n).into()).collect(),
    );
    let (in10, hits) = time_per(20, || col.resolve_filter_doc_ids(&in_filter).unwrap());
    assert_eq!(hits.len(), 10);

    let gt_filter = Filter::Gt("page_url".into(), "https://example.com/users/5".into());
    let (range_gt, hits) = time_per(20, || col.resolve_filter_doc_ids(&gt_filter).unwrap());
    let expected_gt = (0..n)
        .filter(|&i| page_url(i).as_str() > "https://example.com/users/5")
        .count();
    assert_eq!(hits.len(), expected_gt);

    let selective = Filter::Eq("bucket".into(), 7i64.into());
    let facets = [FacetSpec::terms("page_url").with_limit(10)];
    let (facet, _) = time_per(10, || col.facet(Some(&selective), &facets).unwrap());

    let order = [OrderBySpec::asc("page_url")];
    let (order_lat, _) = time_per(10, || col.order_by(&order, Some(&selective), 10).unwrap());

    let group_spec = GroupAggregateSpec::new(
        vec!["bucket".into()],
        vec![AggregateSpec::max("page_url"), AggregateSpec::count()],
    )
    .with_limit(10);
    let (group_max, _) = time_per(10, || col.group_by(None, &group_spec).unwrap());

    let group_url_spec =
        GroupAggregateSpec::new(vec!["page_url".into()], vec![AggregateSpec::count()])
            .with_limit(10);
    let (group_url, _) = time_per(10, || col.group_by(None, &group_url_spec).unwrap());

    (
        build_ms,
        cf_bytes,
        eq_hit,
        eq_miss_cold,
        eq_miss,
        in10,
        range_gt,
        facet,
        order_lat,
        group_max,
        group_url,
    )
}

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(120_000);
    println!(
        "{:<10} {:>12} {:>14} {:>10} {:>10} {:>12} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "mode",
        "build_ms",
        "cf_bytes",
        "eq_hit",
        "eq_cold",
        "eq_miss",
        "in10",
        "range_gt",
        "facet",
        "order",
        "g_max",
        "g_url"
    );
    for mode in [Mode::Raw, Mode::Dict, Mode::Fsst, Mode::DictFsst] {
        let (
            build_ms,
            cf_bytes,
            eq_hit,
            eq_cold,
            eq_miss,
            in10,
            range_gt,
            facet,
            order_lat,
            group_max,
            group_url,
        ) = run_case(n, mode);
        println!(
            "{:<10} {:>12.1} {:>14} {:>10.3} {:>10.3} {:>12.3} {:>10.3} {:>10.3} {:>10.3} {:>10.3} {:>10.3} {:>10.3}",
            mode.label(),
            build_ms,
            cf_bytes,
            eq_hit,
            eq_cold,
            eq_miss,
            in10,
            range_gt,
            facet,
            order_lat,
            group_max,
            group_url
        );
    }
}
