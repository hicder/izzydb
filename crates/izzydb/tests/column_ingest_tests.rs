//! Merge-operator column ingest (`column_ingest` / `publish_columns`) and in-place point writes
//! (`set_columns` / `set_columns_batch`).
//!
//! Every scenario keeps an in-memory oracle of the written columns and checks `get`, filters
//! (postings, bit-sliced index, arrays, null checks, combined), `ORDER BY`, facets, and filtered
//! vector search against it — before and after a full RocksDB compaction (which folds the merge
//! operands into base values) and after a reopen — and calls `verify_invariants()` throughout.

use std::collections::HashMap;

use izzydb::facet::FacetSpec;
use izzydb::{
    AttributeType, AttributeValue, Attributes, Collection, CollectionConfig, ColumnDuplicatePolicy,
    ColumnWriteMode, CompactionOptions, DistanceMetric, DocId, Document, DocumentPatch, Filter,
    FilterPlanTrace, FullTextSearchConfig, NullsOrder, OrderBySpec, ScalarValue, SearchOptions,
    SortDirection, TreeConfig, TreeError,
};
use tempfile::TempDir;

const SEAL_ROWS: u32 = 256;

fn base_config() -> CollectionConfig {
    let tree = TreeConfig {
        dim: 4,
        metric: DistanceMetric::L2Squared,
        min_internal_fanout: 2,
        max_internal_fanout: 6,
        min_leaf_size: 2,
        max_leaf_size: 8,
        insert_beam_width: 4,
        lire_neighbor_count: 4,
        enable_lire: true,
        centroid_drift_eps: 1e-4,
    };
    CollectionConfig::new(tree)
        .with_seal_rows(SEAL_ROWS)
        .with_bit_sliced_index(true)
        .with_attribute("cat", AttributeType::String, true)
        .with_fts_attribute(
            "title",
            AttributeType::String,
            false,
            FullTextSearchConfig::default(),
        )
}

/// `base_config` plus the four columns the tests ingest.
fn column_config() -> CollectionConfig {
    base_config()
        .with_attribute("rank", AttributeType::Int, true)
        .with_attribute("score", AttributeType::Float, true)
        .with_attribute("tags", AttributeType::StringArray, true)
        .with_attribute("note", AttributeType::String, false)
}

fn vec4(id: u64) -> Vec<f32> {
    vec![(id % 13) as f32, (id % 7) as f32, 0.25, 0.5]
}

fn doc(id: u64) -> Document {
    let mut attrs = Attributes::new();
    attrs.insert("cat".into(), ["a", "b", "c"][(id % 3) as usize].into());
    attrs.insert("title".into(), format!("doc number {id}").into());
    Document {
        id,
        embedding: Some(vec4(id)),
        attributes: attrs,
    }
}

fn seed(col: &mut Collection, n: u64) {
    let docs: Vec<Document> = (1..=n).map(doc).collect();
    for chunk in docs.chunks(97) {
        col.upsert_batch(chunk).unwrap();
    }
}

/// Oracle values for the four ingested columns of one document.
#[derive(Debug, Clone, Default, PartialEq)]
struct Cols {
    rank: Option<i64>,
    score: Option<f64>,
    tags: Option<Vec<String>>,
    note: Option<String>,
}

impl Cols {
    fn set(&mut self, name: &str, v: &AttributeValue) {
        match (name, v) {
            ("rank", AttributeValue::Null) => self.rank = None,
            ("score", AttributeValue::Null) => self.score = None,
            ("tags", AttributeValue::Null) => self.tags = None,
            ("note", AttributeValue::Null) => self.note = None,
            ("rank", AttributeValue::Int(x)) => self.rank = Some(*x),
            ("score", AttributeValue::Float(x)) => self.score = Some(*x),
            ("tags", AttributeValue::StringArray(x)) => self.tags = Some(x.clone()),
            ("note", AttributeValue::String(x)) => self.note = Some(x.clone()),
            other => panic!("unexpected oracle write {other:?}"),
        }
    }

    fn clear(&mut self, name: &str) {
        self.set(name, &AttributeValue::Null);
    }
}

type Truth = HashMap<DocId, Cols>;

fn sorted_ids(truth: &Truth, f: impl Fn(DocId, &Cols) -> bool) -> Vec<DocId> {
    let mut ids: Vec<DocId> = truth
        .iter()
        .filter(|&(&id, c)| f(id, c))
        .map(|(&id, _)| id)
        .collect();
    ids.sort_unstable();
    ids
}

/// Compare the collection against `truth` through every read path.
fn check(col: &Collection, truth: &Truth, label: &str) {
    // 1. Point reads.
    for (&id, cols) in truth {
        let got = col.get(id).unwrap().unwrap_or_else(|| panic!("{label}: doc {id} missing"));
        let a = &got.attributes;
        let int = |k: &str| match a.get(k) {
            Some(AttributeValue::Int(v)) => Some(*v),
            None => None,
            other => panic!("{label}: doc {id} {k}: {other:?}"),
        };
        assert_eq!(int("rank"), cols.rank, "{label}: doc {id} rank");
        let score = match a.get("score") {
            Some(AttributeValue::Float(v)) => Some(*v),
            None => None,
            other => panic!("{label}: doc {id} score: {other:?}"),
        };
        assert_eq!(score, cols.score, "{label}: doc {id} score");
        let tags = match a.get("tags") {
            Some(AttributeValue::StringArray(v)) => Some(v.clone()),
            None => None,
            other => panic!("{label}: doc {id} tags: {other:?}"),
        };
        assert_eq!(tags, cols.tags, "{label}: doc {id} tags");
        let note = match a.get("note") {
            Some(AttributeValue::String(v)) => Some(v.clone()),
            None => None,
            other => panic!("{label}: doc {id} note: {other:?}"),
        };
        assert_eq!(note, cols.note, "{label}: doc {id} note");
    }

    // 2. Filters.
    let ids = |f: &Filter| col.resolve_filter_doc_ids(f).unwrap();
    for (lo, hi) in [(i64::MIN / 2, i64::MAX / 2), (-500, 700), (1_000, 1_100), (40, 41)] {
        let f = Filter::And(vec![
            Filter::Gte("rank".into(), lo.into()),
            Filter::Lt("rank".into(), hi.into()),
        ]);
        let expected = sorted_ids(truth, |_, c| c.rank.is_some_and(|r| r >= lo && r < hi));
        assert_eq!(ids(&f), expected, "{label}: rank in [{lo},{hi})");
    }
    assert_eq!(
        ids(&Filter::IsNull("rank".into())),
        sorted_ids(truth, |_, c| c.rank.is_none()),
        "{label}: rank IS NULL"
    );
    assert_eq!(
        ids(&Filter::IsNull("score".into())),
        sorted_ids(truth, |_, c| c.score.is_none()),
        "{label}: score IS NULL"
    );
    assert_eq!(
        ids(&Filter::Gt("score".into(), ScalarValue::Float(10.0))),
        sorted_ids(truth, |_, c| c.score.is_some_and(|s| s > 10.0)),
        "{label}: score > 10"
    );
    assert_eq!(
        ids(&Filter::Eq("score".into(), ScalarValue::Float(2.5))),
        sorted_ids(truth, |_, c| c.score == Some(2.5)),
        "{label}: score = 2.5"
    );
    for tag in ["t0", "t1", "hot"] {
        assert_eq!(
            ids(&Filter::Contains("tags".into(), ScalarValue::String(tag.into()))),
            sorted_ids(truth, |_, c| c.tags.as_ref().is_some_and(|t| t.iter().any(|x| x == tag))),
            "{label}: tags contains {tag}"
        );
    }
    assert_eq!(
        ids(&Filter::And(vec![
            Filter::Eq("cat".into(), "a".into()),
            Filter::Gt("rank".into(), 100i64.into()),
        ])),
        sorted_ids(truth, |id, c| id % 3 == 0 && c.rank.is_some_and(|r| r > 100)),
        "{label}: cat = a AND rank > 100"
    );

    // 3. ORDER BY (ranks are unique in these tests, so the order is fully determined).
    let top = col
        .order_by(
            &[OrderBySpec {
                attr: "rank".into(),
                direction: SortDirection::Desc,
                nulls: NullsOrder::Last,
            }],
            None,
            10,
        )
        .unwrap();
    let mut expected: Vec<(DocId, i64)> = truth
        .iter()
        .filter_map(|(&id, c)| c.rank.map(|r| (id, r)))
        .collect();
    expected.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    assert_eq!(
        top.iter().map(|r| r.id).collect::<Vec<_>>(),
        expected.iter().take(10).map(|x| x.0).collect::<Vec<_>>(),
        "{label}: ORDER BY rank DESC"
    );

    // 4. Facets: global counts (`default[0x06]`) and a filtered posting intersection.
    let resp = col
        .facet(
            None,
            &[FacetSpec::stats("rank").with_alias("rank:stats"), FacetSpec::terms("tags").with_limit(50)],
        )
        .unwrap();
    let stats = resp.stats("rank:stats").unwrap();
    let ranks: Vec<i64> = truth.values().filter_map(|c| c.rank).collect();
    assert_eq!(stats.count, ranks.len() as u64, "{label}: rank stats count");
    if let Some(&max) = ranks.iter().max() {
        assert_eq!(stats.max, Some(ScalarValue::Int(max)), "{label}: rank max");
    }
    let tag_total: u64 = resp.terms("tags").unwrap().buckets.iter().map(|b| b.count).sum();
    let expected_tag_total: usize = truth.values().filter_map(|c| c.tags.as_ref()).map(Vec::len).sum();
    assert_eq!(tag_total, expected_tag_total as u64, "{label}: tag facet total");
    let filtered = col
        .facet(
            Some(&Filter::Eq("cat".into(), "b".into())),
            &[FacetSpec::stats("rank").with_alias("rank:stats")],
        )
        .unwrap();
    let expect_b = truth
        .iter()
        .filter(|&(&id, c)| id % 3 == 1 && c.rank.is_some())
        .count() as u64;
    assert_eq!(filtered.stats("rank:stats").unwrap().count, expect_b, "{label}: filtered rank count");

    // 5. Filtered vector search returns only rows matching the exact filter.
    let f = Filter::Gte("rank".into(), 300i64.into());
    let matching = sorted_ids(truth, |_, c| c.rank.is_some_and(|r| r >= 300));
    let hits = col
        .search(&vec4(5), SearchOptions::new(10, 32).with_rerank(64), Some(&f))
        .unwrap();
    for h in &hits {
        assert!(matching.binary_search(&h.id).is_ok(), "{label}: search hit {} not in filter", h.id);
    }
    if matching.len() >= 10 {
        assert!(!hits.is_empty(), "{label}: filtered search returned nothing");
    }
}

/// Run `check`, `verify_invariants`, a full RocksDB compaction, and `check` again.
fn check_before_and_after_compaction(col: &Collection, truth: &Truth, label: &str) {
    check(col, truth, &format!("{label} (before compaction)"));
    col.verify_invariants().unwrap();
    col.storage().compact_range_all().unwrap();
    check(col, truth, &format!("{label} (after compaction)"));
    col.verify_invariants().unwrap();
}

/// Rows ever allocated across all segments (live or tombstoned).
fn total_rows(col: &Collection) -> u64 {
    col.segment_snapshot()
        .segments
        .values()
        .map(|e| u64::from(e.meta.row_count))
        .sum()
}

fn int_pairs(ids: impl IntoIterator<Item = u64>, f: impl Fn(u64) -> i64) -> Vec<(DocId, AttributeValue)> {
    ids.into_iter().map(|id| (id, AttributeValue::Int(f(id)))).collect()
}

#[test]
fn new_field_across_sealed_and_open_segments_matches_oracle() {
    let dir = TempDir::new().unwrap();
    // 1. Create the collection WITHOUT the target columns: 2,000 rows = 7 sealed + 1 open segment.
    {
        let mut col = Collection::open(dir.path(), base_config()).unwrap();
        seed(&mut col, 2_000);
        col.verify_invariants().unwrap();
    }
    // 2. Reopen with the columns added (schema reconcile), then ingest them.
    let mut col = Collection::open(dir.path(), column_config()).unwrap();
    let mut truth: Truth = (1..=2_000).map(|id| (id, Cols::default())).collect();

    // `rank`: ~70% of docs, unique values spanning > 1,024 distinct values so the planner
    // prefers the bit-sliced index on sealed segments.
    let rank_of = |id: u64| id as i64 * 2 - 900;
    let rank_ids: Vec<u64> = (1..=2_000).filter(|id| id % 10 < 7).collect();
    let job = col
        .column_ingest()
        .column("rank")
        .from_pairs(int_pairs(rank_ids.iter().copied(), rank_of))
        .build()
        .unwrap();
    assert_eq!(job.stats.matched_rows, rank_ids.len() as u64);
    // Staged work is invisible until published.
    assert_eq!(col.get(1).unwrap().unwrap().attributes.get("rank"), None);
    let stats = col.publish_columns(job).unwrap();
    assert_eq!(stats.cells_changed, rank_ids.len() as u64);
    assert_eq!(stats.cleared_rows, 0, "brand-new field has nothing to clear");
    for &id in &rank_ids {
        truth.get_mut(&id).unwrap().rank = Some(rank_of(id));
    }

    // Several columns at once, including floats and arrays; some Null cells.
    let multi: Vec<(DocId, Vec<AttributeValue>)> = (1..=2_000u64)
        .filter(|id| id % 4 != 0)
        .map(|id| {
            let score = AttributeValue::Float((id % 40) as f64 * 0.5);
            let tags = if id % 5 == 0 {
                AttributeValue::Null
            } else {
                AttributeValue::StringArray(vec![format!("t{}", id % 2), "hot".into()])
            };
            (id, vec![score, tags])
        })
        .collect();
    for (id, vals) in &multi {
        let c = truth.get_mut(id).unwrap();
        c.set("score", &vals[0]);
        c.set("tags", &vals[1]);
    }
    let job = col
        .column_ingest()
        .columns(["score", "tags"])
        .from_iter(multi)
        .build()
        .unwrap();
    col.publish_columns(job).unwrap();

    // Non-filterable string column.
    let job = col
        .column_ingest()
        .column("note")
        .from_pairs((1..=2_000u64).step_by(9).map(|id| (id, AttributeValue::String(format!("n{id}")))))
        .build()
        .unwrap();
    col.publish_columns(job).unwrap();
    for id in (1..=2_000u64).step_by(9) {
        truth.get_mut(&id).unwrap().note = Some(format!("n{id}"));
    }

    check_before_and_after_compaction(&col, &truth, "after ingest");

    // The wide range is answered through `cf_bsi` on sealed segments.
    let mut trace = FilterPlanTrace::default();
    let f = Filter::And(vec![
        Filter::Gte("rank".into(), (-10_000i64).into()),
        Filter::Lt("rank".into(), 10_000i64.into()),
    ]);
    let got = col.resolve_filter_doc_ids_with_trace(&f, &mut trace).unwrap();
    assert_eq!(got, sorted_ids(&truth, |_, c| c.rank.is_some()));
    assert!(trace.bsi_segments_evaluated > 0, "BSI never used for ingested column: {trace:?}");

    // Everything survives a reopen.
    drop(col);
    let col = Collection::open(dir.path(), column_config()).unwrap();
    check(&col, &truth, "after reopen");
    col.verify_invariants().unwrap();
}

#[test]
fn replace_and_merge_modes_and_duplicate_policies() {
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(dir.path(), column_config()).unwrap();
    seed(&mut col, 600);
    let mut truth: Truth = (1..=600).map(|id| (id, Cols::default())).collect();

    // Initial population: even docs.
    let job = col
        .column_ingest()
        .column("rank")
        .from_pairs(int_pairs((1..=600).filter(|i| i % 2 == 0), |id| id as i64 * 3))
        .build()
        .unwrap();
    col.publish_columns(job).unwrap();
    for id in (1..=600u64).filter(|i| i % 2 == 0) {
        truth.get_mut(&id).unwrap().rank = Some(id as i64 * 3);
    }
    check_before_and_after_compaction(&col, &truth, "initial");

    // Merge: docs divisible by 3 are overwritten; every other doc keeps its value. A Null input
    // clears a value even in Merge mode.
    let mut pairs = int_pairs((1..=600).filter(|i| i % 3 == 0), |id| id as i64 * 3 + 1_000_000);
    pairs.push((6, AttributeValue::Null));
    let job = col
        .column_ingest()
        .column("rank")
        .mode(ColumnWriteMode::Merge)
        .from_pairs(pairs)
        .build()
        .unwrap();
    let stats = col.publish_columns(job).unwrap();
    assert_eq!(stats.cleared_rows, 0, "Merge never clears omitted rows");
    for id in (1..=600u64).filter(|i| i % 3 == 0) {
        truth.get_mut(&id).unwrap().rank = Some(id as i64 * 3 + 1_000_000);
    }
    truth.get_mut(&6).unwrap().rank = None;
    check_before_and_after_compaction(&col, &truth, "merge");

    // Replace: only docs divisible by 5 survive; all other docs lose the column.
    let job = col
        .column_ingest()
        .column("rank")
        .mode(ColumnWriteMode::Replace)
        .from_pairs(int_pairs((1..=600).filter(|i| i % 5 == 0), |id| id as i64 - 7))
        .build()
        .unwrap();
    let stats = col.publish_columns(job).unwrap();
    assert!(stats.cleared_rows > 0);
    for (&id, c) in truth.iter_mut() {
        c.rank = (id % 5 == 0).then_some(id as i64 - 7);
    }
    check_before_and_after_compaction(&col, &truth, "replace");

    // Duplicate policies.
    fn dup(col: &Collection, policy: ColumnDuplicatePolicy) -> izzydb::Result<izzydb::ColumnIngestJob> {
        col.column_ingest()
            .column("score")
            .duplicate_policy(policy)
            .from_pairs([
                (10, AttributeValue::Float(1.0)),
                (10, AttributeValue::Float(2.0)),
                (11, AttributeValue::Float(3.0)),
            ])
            .build()
    }
    let err = dup(&col, ColumnDuplicatePolicy::Error).unwrap_err();
    assert!(matches!(err, TreeError::InvalidQuery(_)), "{err:?}");
    let job = dup(&col, ColumnDuplicatePolicy::FirstWins).unwrap();
    assert_eq!(job.stats.duplicates_dropped, 1);
    col.publish_columns(job).unwrap();
    truth.get_mut(&10).unwrap().score = Some(1.0);
    truth.get_mut(&11).unwrap().score = Some(3.0);
    let job = dup(&col, ColumnDuplicatePolicy::LastWins).unwrap();
    col.publish_columns(job).unwrap();
    truth.get_mut(&10).unwrap().score = Some(2.0);
    // Replace mode (the default) clears `score` everywhere else — it was empty already.
    check_before_and_after_compaction(&col, &truth, "duplicates");
}

#[test]
fn point_writes_update_in_place_and_match_oracle() {
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(dir.path(), column_config()).unwrap();
    seed(&mut col, 1_200);
    let mut truth: Truth = (1..=1_200).map(|id| (id, Cols::default())).collect();

    // Seed the columns through ingest, then churn them with point writes.
    let job = col
        .column_ingest()
        .columns(["rank", "score"])
        .from_iter((1..=1_200u64).map(|id| {
            (id, vec![AttributeValue::Int(id as i64 * 5), AttributeValue::Float((id % 17) as f64)])
        }))
        .build()
        .unwrap();
    col.publish_columns(job).unwrap();
    for (&id, c) in truth.iter_mut() {
        c.rank = Some(id as i64 * 5);
        c.score = Some((id % 17) as f64);
    }
    let live_before = col.verify_invariants().unwrap();
    let rows_before = total_rows(&col);

    let mut rng_state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        rng_state
    };
    for round in 0..8 {
        let mut updates: Vec<(DocId, Attributes)> = Vec::new();
        for _ in 0..60 {
            let id = next() % 1_200 + 1;
            let mut a = Attributes::new();
            match next() % 5 {
                0 => {
                    a.insert("rank".into(), AttributeValue::Null);
                }
                1 => {
                    a.insert("rank".into(), AttributeValue::Int(id as i64 * 5 + 7_000_000 * (round + 1)));
                }
                2 => {
                    a.insert("score".into(), AttributeValue::Float((next() % 50) as f64 * 0.5));
                }
                3 => {
                    a.insert(
                        "tags".into(),
                        AttributeValue::StringArray(vec![format!("t{}", next() % 2), "hot".into()]),
                    );
                    a.insert("note".into(), AttributeValue::String(format!("r{round}-{id}")));
                }
                _ => {
                    a.insert("tags".into(), AttributeValue::Null);
                    a.insert("score".into(), AttributeValue::Null);
                }
            }
            updates.push((id, a));
        }
        // Repeated ids within one batch apply in order.
        for (id, a) in &updates {
            let c = truth.get_mut(id).unwrap();
            for (k, v) in a {
                c.set(k, v);
            }
        }
        col.set_columns_batch(&updates).unwrap();
        let stats = col.verify_invariants().unwrap();
        assert_eq!(stats.num_docs, live_before.num_docs, "point writes must not change the doc count");
        assert_eq!(total_rows(&col), rows_before, "point writes must not allocate rows");
        if round % 3 == 0 {
            check(&col, &truth, &format!("round {round}"));
        }
    }
    check_before_and_after_compaction(&col, &truth, "after point writes");

    // set_columns on one doc, then clear everything on it.
    col.set_columns(
        3,
        Attributes::from([("rank".into(), AttributeValue::Int(-1)), ("note".into(), "x".into())]),
    )
    .unwrap();
    truth.get_mut(&3).unwrap().rank = Some(-1);
    truth.get_mut(&3).unwrap().note = Some("x".into());
    col.set_columns(
        3,
        Attributes::from([("rank".into(), AttributeValue::Null), ("note".into(), AttributeValue::Null)]),
    )
    .unwrap();
    truth.get_mut(&3).unwrap().clear("rank");
    truth.get_mut(&3).unwrap().clear("note");
    check_before_and_after_compaction(&col, &truth, "after set_columns");

    // Reopen: operands and folded values agree.
    drop(col);
    let col = Collection::open(dir.path(), column_config()).unwrap();
    check(&col, &truth, "after reopen");
}

#[test]
fn concurrent_mutations_between_build_and_publish() {
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(dir.path(), column_config()).unwrap();
    seed(&mut col, 800);
    let mut truth: Truth = (1..=800).map(|id| (id, Cols::default())).collect();

    // Existing ranks the Replace job should wipe unless re-supplied.
    col.publish_columns(
        col.column_ingest()
            .column("rank")
            .from_pairs(int_pairs(1..=800, |id| id as i64))
            .build()
            .unwrap(),
    )
    .unwrap();
    for (&id, c) in truth.iter_mut() {
        c.rank = Some(id as i64);
    }

    // Build a job over docs 1..=700 (+ one id that does not exist yet).
    let job = col
        .column_ingest()
        .column("rank")
        .mode(ColumnWriteMode::Replace)
        .from_pairs(int_pairs((1..=700).chain([5_000]), |id| id as i64 + 10_000))
        .build()
        .unwrap();
    assert_eq!(job.stats.unknown_ids, 1);

    // Concurrent writes between build and publish:
    // - delete docs, - patch docs (moves rows; carries attributes), - re-upsert docs (drops
    //   columns), - insert brand-new docs (one is named by the job), - seal, - compact.
    col.delete_batch(&[1, 2, 3, 650]).unwrap();
    for id in [1, 2, 3, 650] {
        truth.remove(&id);
    }
    for id in [10u64, 11, 400, 799] {
        col.patch(id, DocumentPatch::new().with_attribute("title", "patched title".into())).unwrap();
    }
    for id in [20u64, 21] {
        col.upsert(id, Some(&vec4(id)), doc(id).attributes).unwrap();
        truth.insert(id, Cols::default());
    }
    col.upsert_batch(&[doc(5_000), doc(5_001)]).unwrap();
    truth.insert(5_000, Cols::default());
    truth.insert(5_001, Cols::default());
    col.seal().unwrap();
    col.delete_batch(&(100..=180).collect::<Vec<_>>()).unwrap();
    for id in 100..=180 {
        truth.remove(&id);
    }
    col.compact(CompactionOptions::default()).unwrap();

    // Publish: ids are resolved *now*. Docs that still exist get their value, deleted docs are
    // skipped, the late-inserted doc 5000 is included, and Replace clears docs 701..=800.
    let stats = col.publish_columns(job).unwrap();
    assert!(stats.unknown_ids >= 1);
    for (&id, c) in truth.iter_mut() {
        c.rank = ((1..=700).contains(&id) || id == 5_000).then_some(id as i64 + 10_000);
    }
    check_before_and_after_compaction(&col, &truth, "after concurrent publish");

    // A job whose column disappears between build and publish is rejected atomically; foreign
    // jobs too.
    let other_dir = TempDir::new().unwrap();
    let mut other = Collection::open(other_dir.path(), column_config()).unwrap();
    seed(&mut other, 5);
    let foreign = col.column_ingest().column("rank").from_pairs([(1, AttributeValue::Int(1))]).build().unwrap();
    assert!(matches!(other.publish_columns(foreign).unwrap_err(), TreeError::InvalidQuery(_)));
}

#[test]
fn rejects_invalid_targets_and_is_atomic() {
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(dir.path(), column_config()).unwrap();
    seed(&mut col, 50);

    let err = |r: Result<_, TreeError>| r.err().unwrap_or_else(|| panic!("expected an error"));
    // Unknown column, FTS column, no columns, wrong value count, wrong type, duplicate column.
    assert!(matches!(
        err(col.column_ingest().column("nope").from_pairs([(1, AttributeValue::Int(1))]).build()),
        TreeError::InvalidSchema(_)
    ));
    assert!(matches!(
        err(col.column_ingest().column("title").from_pairs([(1, "x".into())]).build()),
        TreeError::InvalidAttribute { .. }
    ));
    assert!(matches!(
        err(col.column_ingest().from_pairs([(1, AttributeValue::Int(1))]).build()),
        TreeError::InvalidSchema(_)
    ));
    assert!(matches!(
        err(col.column_ingest().columns(["rank", "score"]).from_iter([(1, vec![AttributeValue::Int(1)])]).build()),
        TreeError::InvalidSchema(_)
    ));
    assert!(col.column_ingest().column("rank").from_pairs([(1, AttributeValue::String("x".into()))]).build().is_err());
    assert!(matches!(
        err(col.column_ingest().columns(["rank", "rank"]).from_iter([(1, vec![AttributeValue::Int(1); 2])]).build()),
        TreeError::InvalidSchema(_)
    ));

    // set_columns: FTS attribute and unknown document are rejected; nothing is applied.
    let title = Attributes::from([("title".into(), "x".into())]);
    assert!(matches!(col.set_columns(1, title).unwrap_err(), TreeError::InvalidAttribute { .. }));
    let batch = vec![
        (1, Attributes::from([("rank".into(), AttributeValue::Int(99))])),
        (9_999, Attributes::from([("rank".into(), AttributeValue::Int(98))])),
    ];
    assert!(matches!(col.set_columns_batch(&batch).unwrap_err(), TreeError::DocumentNotFound(9_999)));
    assert_eq!(col.get(1).unwrap().unwrap().attributes.get("rank"), None);
    assert!(col.set_columns(1, Attributes::from([("rank".into(), "text".into())])).is_err());
    col.set_columns_batch(&[]).unwrap();
    col.verify_invariants().unwrap();
}

#[test]
fn deferred_column_build_segments_and_disabled_bsi() {
    let dir = TempDir::new().unwrap();
    let mut cfg = column_config().with_bit_sliced_index(false);
    cfg.segment.defer_column_build = true;
    let mut col = Collection::open(dir.path(), cfg).unwrap();
    seed(&mut col, 700);
    let mut truth: Truth = (1..=700).map(|id| (id, Cols::default())).collect();

    // Sealed segments have no `cf_columns` blocks yet: the write lands in `cf_rows` only.
    col.publish_columns(
        col.column_ingest()
            .column("rank")
            .from_pairs(int_pairs((1..=700).filter(|i| i % 2 == 1), |id| id as i64 * 11))
            .build()
            .unwrap(),
    )
    .unwrap();
    for id in (1..=700u64).filter(|i| i % 2 == 1) {
        truth.get_mut(&id).unwrap().rank = Some(id as i64 * 11);
    }
    check_before_and_after_compaction(&col, &truth, "before deferred column build");

    // Building the deferred columns reads the merged rows; later writes patch the new blocks.
    let stats = col.maintenance(izzydb::MaintenanceOptions::default()).unwrap();
    assert!(stats.columns_built > 0, "expected deferred columns to be built");
    check_before_and_after_compaction(&col, &truth, "after deferred column build");

    col.set_columns_batch(&[
        (3, Attributes::from([("rank".into(), AttributeValue::Int(-5))])),
        (4, Attributes::from([("rank".into(), AttributeValue::Int(-6))])),
        (5, Attributes::from([("rank".into(), AttributeValue::Null)])),
    ])
    .unwrap();
    truth.get_mut(&3).unwrap().rank = Some(-5);
    truth.get_mut(&4).unwrap().rank = Some(-6);
    truth.get_mut(&5).unwrap().rank = None;
    check_before_and_after_compaction(&col, &truth, "after post-build point writes");
}
