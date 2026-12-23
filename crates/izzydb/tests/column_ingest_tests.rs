//! Column ingest tests: merge-operator whole-column build/publish (Replace/Merge,
//! duplicate policies), publish-time resolution of concurrent mutations, in-place point
//! writes across open/sealed segments, and query parity (filters, ORDER BY, facets,
//! RankBy, vector search) verified against a brute-force oracle before and after
//! compaction.

use std::collections::HashMap;

use izzydb::facet::{FacetRange, FacetSpec};
use izzydb::{
    AggregateSpec, AggregateValue, AttributeType, AttributeValue, Attributes, Collection,
    CollectionConfig, DecayMode, ColumnDuplicatePolicy, ColumnWriteMode, DistanceMetric,
    Document, DocumentPatch, Filter, FullTextSearchConfig, GroupAggregateSpec,
    MaintenanceOptions, NullsOrder, OrderBySpec, RankBy, ScalarValue, SearchOptions,
    SortDirection, TreeConfig, TreeError,
};
use tempfile::TempDir;

fn test_config(seal_rows: u32) -> CollectionConfig {
    let tree = TreeConfig {
        dim: 4,
        metric: DistanceMetric::L2Squared,
        vector_storage_dtype: Default::default(),
        rabitq_bits: 1,
        min_internal_fanout: 2,
        max_internal_fanout: 6,
        min_leaf_size: 2,
        max_leaf_size: 8,
        insert_beam_width: 4,
        lire_neighbor_count: 4,
        enable_lire: true,
        centroid_drift_eps: 1e-4,
        max_replicas: 1,
        boundary_epsilon: 0.0,
        soar_lambda: 0.0,
        enable_rng_pruning: false,
    };
    CollectionConfig::new(tree)
        .with_seal_rows(seal_rows)
        .with_attribute("cat", AttributeType::String, true)
        .with_fts_attribute(
            "title",
            AttributeType::String,
            false,
            FullTextSearchConfig::default(),
        )
        .with_attribute("pop", AttributeType::Float, true)
        .with_attribute("rank_i", AttributeType::Int, true)
        .with_attribute("labels", AttributeType::StringArray, true)
        .with_attribute("raw_score", AttributeType::Float, false)
}

fn vec4(x: f32, y: f32) -> Vec<f32> {
    vec![x, y, 0.25, 0.5]
}

fn make_inline_doc(id: u64, cat: &str, title: &str, x: f32) -> Document {
    let mut attrs = Attributes::new();
    attrs.insert("cat".into(), AttributeValue::String(cat.into()));
    attrs.insert("title".into(), AttributeValue::String(title.into()));
    Document {
        id,
        embedding: Some(vec4(x, (id % 7) as f32)),
        attributes: attrs,
    }
}

#[test]
fn column_ingest_ingest_replace_merge_duplicates_and_sst_path() {
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(dir.path(), test_config(16)).unwrap();

    let docs: Vec<Document> = (1..=60)
        .map(|i| make_inline_doc(i, if i % 2 == 0 { "even" } else { "odd" }, "alpha", i as f32))
        .collect();
    col.upsert_batch(&docs).unwrap();

    // 1. Duplicate policy Error rejects duplicate DocIds.
    let err = col
        .column_ingest()
        .column("pop")
        .duplicate_policy(ColumnDuplicatePolicy::Error)
        .from_pairs([(1, AttributeValue::Float(1.0)), (1, AttributeValue::Float(2.0))])
        .build()
        .unwrap_err();
    assert!(matches!(err, TreeError::InvalidSchema(_)));

    // 2. Duplicate policy FirstWins.
    let job = col
        .column_ingest()
        .columns(["pop", "labels"])
        .mode(ColumnWriteMode::Replace)
        .duplicate_policy(ColumnDuplicatePolicy::FirstWins)
        .from_iter([
            (
                10,
                vec![
                    AttributeValue::Float(100.0),
                    AttributeValue::StringArray(vec!["hot".into(), "featured".into()]),
                ],
            ),
            (
                10,
                vec![
                    AttributeValue::Float(999.0),
                    AttributeValue::StringArray(vec!["wrong".into()]),
                ],
            ),
            (
                20,
                vec![
                    AttributeValue::Float(200.0),
                    AttributeValue::StringArray(vec!["sale".into()]),
                ],
            ),
            (
                999_999,
                vec![
                    AttributeValue::Float(5.0),
                    AttributeValue::StringArray(vec!["unknown".into()]),
                ],
            ),
        ])
        .build()
        .unwrap();
    assert_eq!(job.stats.columns, 2);
    assert_eq!(job.stats.unknown_ids, 1);
    assert_eq!(job.stats.matched_rows, 2);
    // Before publish: staged job must remain invisible!
    assert!(!col.get(10).unwrap().unwrap().attributes.contains_key("pop"));

    let pub_stats = col.publish_columns(job).unwrap();
    assert_eq!(pub_stats.columns, 2);
    assert_eq!(
        col.get(10).unwrap().unwrap().attributes.get("pop"),
        Some(&AttributeValue::Float(100.0))
    );
    assert_eq!(
        col.get(10).unwrap().unwrap().attributes.get("labels"),
        Some(&AttributeValue::StringArray(vec![
            "hot".into(),
            "featured".into()
        ]))
    );
    assert!(!col.get(1).unwrap().unwrap().attributes.contains_key("pop"));

    // 3. Merge overlays without wiping omitted docs; LastWins picks last value.
    let merge_job = col
        .column_ingest()
        .column("pop")
        .mode(ColumnWriteMode::Merge)
        .duplicate_policy(ColumnDuplicatePolicy::LastWins)
        .from_pairs([
            (20, AttributeValue::Float(250.0)),
            (20, AttributeValue::Float(275.0)),
            (30, AttributeValue::Float(300.0)),
        ])
        .build()
        .unwrap();
    col.publish_columns(merge_job).unwrap();

    assert_eq!(
        col.get(10).unwrap().unwrap().attributes.get("pop"),
        Some(&AttributeValue::Float(100.0)),
        "omitted doc retains prior value under Merge"
    );
    assert_eq!(
        col.get(20).unwrap().unwrap().attributes.get("pop"),
        Some(&AttributeValue::Float(275.0))
    );
    assert_eq!(
        col.get(30).unwrap().unwrap().attributes.get("pop"),
        Some(&AttributeValue::Float(300.0))
    );

    // 4. Replace clears omitted docs (30 -> Null) when replaced cleanly.
    let rep_job = col
        .column_ingest()
        .column("pop")
        .mode(ColumnWriteMode::Replace)
        .from_pairs([(10, AttributeValue::Float(50.0))])
        .build()
        .unwrap();
    col.publish_columns(rep_job).unwrap();
    assert_eq!(
        col.get(10).unwrap().unwrap().attributes.get("pop"),
        Some(&AttributeValue::Float(50.0))
    );
    assert!(!col.get(20).unwrap().unwrap().attributes.contains_key("pop"));
    assert!(!col.get(30).unwrap().unwrap().attributes.contains_key("pop"));
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::IsNotNull("pop".into()))
            .unwrap(),
        vec![10]
    );
}

#[test]
fn column_ingest_concurrent_mutations_between_build_and_publish() {
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(dir.path(), test_config(10)).unwrap();

    // Seed 25 docs across 3 segments.
    let init_docs: Vec<Document> = (1..=25)
        .map(|i| make_inline_doc(i, "seed", "gamma", i as f32))
        .collect();
    col.upsert_batch(&init_docs).unwrap();

    // Build whole-column Replace job updating pop for docs 1..=35 (including not-yet-inserted 26..=32!).
    let job = col
        .column_ingest()
        .column("pop")
        .mode(ColumnWriteMode::Replace)
        .from_pairs((1..=35).map(|i| (i, AttributeValue::Float(i as f64 * 10.0))))
        .build()
        .unwrap();

    // Mutate concurrently before publish:
    // - Delete docs 2, 3, 15 (< watermark)
    col.delete_batch(&[2, 3, 15]).unwrap();
    // - Inline-update docs 5 (in place, RowId unchanged) and 20 (vector-changing upsert, CoW moves RowId >= watermark)
    col.patch(
        5,
        DocumentPatch::new().with_attribute("cat", AttributeValue::String("moved".into())),
    )
    .unwrap();
    col.upsert(20, Some(&vec4(20.0, 2.0)), {
        let mut a = Attributes::new();
        a.insert("cat".into(), AttributeValue::String("rewritten".into()));
        a
    })
    .unwrap();
    // - Insert new docs 26..=30 (in input) and 99 (not in input)
    let extra: Vec<Document> = (26..=30)
        .chain([99])
        .map(|i| make_inline_doc(i, "new", "gamma", i as f32))
        .collect();
    col.upsert_batch(&extra).unwrap();

    let pub_stats = col.publish_columns(job).unwrap();
    assert_eq!(pub_stats.post_snapshot_deletes, 3); // docs 2, 3, 15 deleted before publish (CoW-moved docs owned DocIds still resolve)
    assert_eq!(pub_stats.catchup_rows, 6); // CoW doc 20 + inserted 26..=30 (doc 5 patched in place)

    // Every live doc in 1..=30 (except deleted 2,3,15) must have pop = id * 10.0; doc 99 must have Null.
    let mut expected_present = Vec::new();
    for id in 1..=30u64 {
        if matches!(id, 2 | 3 | 15) {
            assert!(col.get(id).unwrap().is_none());
        } else {
            expected_present.push(id);
            let doc = col.get(id).unwrap().unwrap();
            assert_eq!(
                doc.attributes.get("pop"),
                Some(&AttributeValue::Float(id as f64 * 10.0)),
                "doc {id} pop mismatch after catch-up publish"
            );
        }
    }
    let doc99 = col.get(99).unwrap().unwrap();
    assert!(!doc99.attributes.contains_key("pop"));

    // Counts and postings must reflect exact live rows (no phantom count from deleted rows!).
    let got_present = col
        .resolve_filter_doc_ids(&Filter::IsNotNull("pop".into()))
        .unwrap();
    assert_eq!(got_present, expected_present);

    // Same test for Merge mode with concurrent inline update carrying prior value when omitted from input.
    let merge_job = col
        .column_ingest()
        .column("pop")
        .mode(ColumnWriteMode::Merge)
        .from_pairs([(10u64, AttributeValue::Float(999.0))])
        .build()
        .unwrap();
    // Doc 6 is patched in place before publish while NOT in merge_job's input -> must keep 60.0!
    col.patch(
        6,
        DocumentPatch::new().with_attribute("cat", AttributeValue::String("moved2".into())),
    )
    .unwrap();
    col.publish_columns(merge_job).unwrap();
    assert_eq!(
        col.get(6).unwrap().unwrap().attributes.get("pop"),
        Some(&AttributeValue::Float(60.0))
    );
    assert_eq!(
        col.get(10).unwrap().unwrap().attributes.get("pop"),
        Some(&AttributeValue::Float(999.0))
    );
}

#[test]
fn column_ingest_dropped_job_has_no_effect_and_reopen_preserves_published_values() {
    let dir = TempDir::new().unwrap();
    {
        let mut col = Collection::open(dir.path(), test_config(16)).unwrap();
        let docs: Vec<Document> = (1..=20)
            .map(|i| make_inline_doc(i, "a", "t", i as f32))
            .collect();
        col.upsert_batch(&docs).unwrap();

        let job1 = col
            .column_ingest()
            .column("pop")
            .from_pairs((1..=20).map(|i| (i, AttributeValue::Float(1.5))))
            .build()
            .unwrap();
        col.publish_columns(job1).unwrap();

        // Build a job and drop it without publishing: build is read-only, so the
        // live values must be untouched.
        let _uncommitted = col
            .column_ingest()
            .column("pop")
            .from_pairs((1..=20).map(|i| (i, AttributeValue::Float(888.0))))
            .build()
            .unwrap();
        assert_eq!(
            col.get(1).unwrap().unwrap().attributes.get("pop"),
            Some(&AttributeValue::Float(1.5))
        );
    }

    // Reopen preserves the published values; the dropped job never landed.
    let mut col = Collection::open(dir.path(), test_config(16)).unwrap();
    assert_eq!(
        col.get(1).unwrap().unwrap().attributes.get("pop"),
        Some(&AttributeValue::Float(1.5))
    );
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::Eq("pop".into(), ScalarValue::Float(888.0)))
            .unwrap(),
        Vec::<u64>::new()
    );

    // Subsequent build+publish works cleanly.
    let job3 = col
        .column_ingest()
        .column("pop")
        .from_pairs((1..=20).map(|i| (i, AttributeValue::Float(3.5))))
        .build()
        .unwrap();
    col.publish_columns(job3).unwrap();
    assert_eq!(
        col.get(1).unwrap().unwrap().attributes.get("pop"),
        Some(&AttributeValue::Float(3.5))
    );
    col.verify_invariants().unwrap();
}

#[test]
fn column_ingest_point_writes_preserve_rowid_and_cow_carryover() {
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(dir.path(), test_config(8)).unwrap();

    let mut d1 = make_inline_doc(1, "books", "rust", 1.0);
    d1.attributes.insert("pop".into(), AttributeValue::Float(10.0));
    d1.attributes.insert("rank_i".into(), AttributeValue::Int(7));
    d1.attributes
        .insert("raw_score".into(), AttributeValue::Float(0.9));
    col.upsert_batch(&[d1, make_inline_doc(2, "music", "jazz", 2.0)])
        .unwrap();

    let row1_before = col.storage().get_id_map(1).unwrap().unwrap();

    // 1. set_columns patches in place and keeps the RowId identical.
    col.set_columns(
        1,
        [("pop".to_string(), AttributeValue::Float(25.0))]
            .into_iter()
            .collect(),
    )
    .unwrap();
    assert_eq!(col.storage().get_id_map(1).unwrap(), Some(row1_before));

    // An attribute-only patch now updates in place and carries every untouched attribute over.
    col.patch(
        1,
        DocumentPatch::new().with_attribute("pop", AttributeValue::Float(30.0)),
    )
    .unwrap();
    assert_eq!(
        col.storage().get_id_map(1).unwrap(),
        Some(row1_before),
        "attribute-only patch stays in place via merge operator"
    );
    let row1_after_patch = col.storage().get_id_map(1).unwrap().unwrap();
    assert_eq!(
        col.get(1).unwrap().unwrap().attributes.get("pop"),
        Some(&AttributeValue::Float(30.0))
    );
    assert_eq!(
        col.get(1).unwrap().unwrap().attributes.get("rank_i"),
        Some(&AttributeValue::Int(7)),
        "untouched attribute must carry over on CoW patch"
    );

    // Full upsert replacement with the same vector: omitted attributes are
    // cleared in place (same RowId, no CoW).
    col.upsert(1, Some(&vec4(1.0, 1.0)), {
        let mut a = Attributes::new();
        a.insert("cat".into(), AttributeValue::String("books".into()));
        a.insert("title".into(), AttributeValue::String("rust".into()));
        a.insert("pop".into(), AttributeValue::Float(40.0));
        a
    })
    .unwrap();
    assert_eq!(
        col.storage().get_id_map(1).unwrap(),
        Some(row1_after_patch),
        "same-vector upsert stays in place and clears omitted attrs"
    );
    let doc1 = col.get(1).unwrap().unwrap();
    assert_eq!(doc1.attributes.get("pop"), Some(&AttributeValue::Float(40.0)));
    assert!(
        !doc1.attributes.contains_key("rank_i"),
        "omitted attribute must be cleared on upsert"
    );

    // Re-set rank_i & raw_score, then perform an inline patch -> RowId stays and values carry over!
    col.set_columns_batch(&[(1, {
        let mut a = Attributes::new();
        a.insert("rank_i".into(), AttributeValue::Int(42));
        a.insert("raw_score".into(), AttributeValue::Float(0.75));
        a
    })])
    .unwrap();

    col.patch(
        1,
        DocumentPatch::new()
            .with_attribute("cat", AttributeValue::String("tech".into()))
            .with_attribute("pop", AttributeValue::Float(55.0)),
    )
    .unwrap();

    let row1_after = col.storage().get_id_map(1).unwrap().unwrap();
    assert_eq!(
        row1_after, row1_before,
        "attribute-only patch must stay in place"
    );

    let doc1_after = col.get(1).unwrap().unwrap();
    assert_eq!(
        doc1_after.attributes.get("cat"),
        Some(&AttributeValue::String("tech".into()))
    );
    assert_eq!(
        doc1_after.attributes.get("pop"),
        Some(&AttributeValue::Float(55.0))
    );
    assert_eq!(
        doc1_after.attributes.get("rank_i"),
        Some(&AttributeValue::Int(42)),
        "untouched attribute must carry over on CoW patch"
    );
    assert_eq!(
        doc1_after.attributes.get("raw_score"),
        Some(&AttributeValue::Float(0.75))
    );
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::Eq("pop".into(), ScalarValue::Float(40.0)))
            .unwrap(),
        Vec::<u64>::new()
    );
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::Eq("pop".into(), ScalarValue::Float(55.0)))
            .unwrap(),
        vec![1]
    );

    // Vector-changing patch falls back to CoW and carries untouched attrs.
    let row_before_vec_patch = col.storage().get_id_map(1).unwrap().unwrap();
    col.patch(
        1,
        DocumentPatch::new()
            .with_embedding(vec4(9.0, 9.0))
            .with_attribute("pop", AttributeValue::Float(56.0)),
    )
    .unwrap();
    let row_after_vec_patch = col.storage().get_id_map(1).unwrap().unwrap();
    assert_ne!(row_after_vec_patch, row_before_vec_patch);
    assert_eq!(
        col.get(1).unwrap().unwrap().attributes.get("rank_i"),
        Some(&AttributeValue::Int(42))
    );

    // Passing the same FTS value stays in place.
    col.patch(
        1,
        DocumentPatch::new()
            .with_attribute("title", AttributeValue::String("rust".into()))
            .with_attribute("pop", AttributeValue::Float(57.0)),
    )
    .unwrap();
    assert_eq!(
        col.storage().get_id_map(1).unwrap(),
        Some(row_after_vec_patch),
        "unchanged FTS value must not force CoW"
    );

    // Changing an FTS attribute falls back to CoW and updates BM25.
    col.patch(
        1,
        DocumentPatch::new().with_attribute("title", AttributeValue::String("golang".into())),
    )
    .unwrap();
    let row_after_fts_patch = col.storage().get_id_map(1).unwrap().unwrap();
    assert_ne!(row_after_fts_patch, row_after_vec_patch);
    assert_eq!(
        col.get(1).unwrap().unwrap().attributes.get("pop"),
        Some(&AttributeValue::Float(57.0))
    );
    let bm25_golang = col
        .query(
            &RankBy::Bm25 {
                attr: "title".into(),
                query: "golang".into(),
                params: None,
            },
            None,
            5,
        )
        .unwrap();
    assert_eq!(bm25_golang.iter().map(|h| h.id).collect::<Vec<_>>(), vec![1]);
    let bm25_rust = col
        .query(
            &RankBy::Bm25 {
                attr: "title".into(),
                query: "rust".into(),
                params: None,
            },
            None,
            5,
        )
        .unwrap();
    assert!(bm25_rust.iter().all(|h| h.id != 1));

    // Same-vector upsert (same FTS) stays in place and clears omitted attrs.
    col.upsert(1, Some(&vec4(9.0, 9.0)), {
        let mut a = Attributes::new();
        a.insert("cat".into(), AttributeValue::String("tech".into()));
        a.insert("title".into(), AttributeValue::String("golang".into()));
        a.insert("pop".into(), AttributeValue::Float(60.0));
        a
    })
    .unwrap();
    assert_eq!(
        col.storage().get_id_map(1).unwrap(),
        Some(row_after_fts_patch),
        "same-vector/same-FTS upsert must stay in place"
    );
    assert!(!col.get(1).unwrap().unwrap().attributes.contains_key("rank_i"));

    // Vector-changing upsert CoWs.
    col.upsert(1, Some(&vec4(7.0, 7.0)), {
        let mut a = Attributes::new();
        a.insert("cat".into(), AttributeValue::String("tech".into()));
        a.insert("title".into(), AttributeValue::String("golang".into()));
        a.insert("pop".into(), AttributeValue::Float(61.0));
        a
    })
    .unwrap();
    let row_after_vec_upsert = col.storage().get_id_map(1).unwrap().unwrap();
    assert_ne!(row_after_vec_upsert, row_after_fts_patch);

    // FTS-changing upsert (same vector) CoWs.
    col.upsert(1, Some(&vec4(7.0, 7.0)), {
        let mut a = Attributes::new();
        a.insert("cat".into(), AttributeValue::String("tech".into()));
        a.insert("title".into(), AttributeValue::String("python".into()));
        a.insert("pop".into(), AttributeValue::Float(62.0));
        a
    })
    .unwrap();
    assert_ne!(
        col.storage().get_id_map(1).unwrap(),
        Some(row_after_vec_upsert)
    );
    col.verify_invariants().unwrap();
}

#[test]
fn column_ingest_overwritten_queries_orderby_facets_rankby_and_maintenance() {
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(dir.path(), test_config(16)).unwrap();

    // 48 docs across 3 segments (2 sealed, 1 open).
    let docs: Vec<Document> = (1..=48)
        .map(|i| {
            let mut d = make_inline_doc(
                i,
                if i % 3 == 0 { "c" } else if i % 3 == 1 { "a" } else { "b" },
                if i % 2 == 0 { "vector search" } else { "storage engine" },
                i as f32,
            );
            d.attributes.insert(
                "pop".into(),
                AttributeValue::Float((i % 5 + 1) as f64 * 10.0),
            );
            d.attributes
                .insert("rank_i".into(), AttributeValue::Int((i % 4) as i64));
            d.attributes.insert(
                "labels".into(),
                AttributeValue::StringArray(vec![format!("g{}", i % 3)]),
            );
            d
        })
        .collect();
    col.upsert_batch(&docs).unwrap();

    // Point-overwrite 10 docs (> 20% of 48 > 5%) across BOTH sealed and open segments:
    // some get new values, doc 5 becomes Null, doc 48 becomes 999.0.
    let mut truth_pop: HashMap<u64, Option<f64>> = (1..=48)
        .map(|i| (i, Some((i % 5 + 1) as f64 * 10.0)))
        .collect();
    let mut truth_labels: HashMap<u64, Vec<String>> = (1..=48)
        .map(|i| (i, vec![format!("g{}", i % 3)]))
        .collect();

    let mut point_updates = Vec::new();
    for id in [1u64, 5, 10, 16, 17, 25, 32, 33, 40, 48] {
        let mut a = Attributes::new();
        if id == 5 {
            a.insert("pop".into(), AttributeValue::Null);
            a.insert("labels".into(), AttributeValue::StringArray(vec!["cleared".into()]));
            truth_pop.insert(id, None);
            truth_labels.insert(id, vec!["cleared".into()]);
        } else {
            let new_pop = if id == 48 { 999.0 } else { 77.0 + (id % 3) as f64 };
            a.insert("pop".into(), AttributeValue::Float(new_pop));
            a.insert("labels".into(), AttributeValue::StringArray(vec!["updated".into()]));
            truth_pop.insert(id, Some(new_pop));
            truth_labels.insert(id, vec!["updated".into()]);
        }
        point_updates.push((id, a));
    }
    col.set_columns_batch(&point_updates).unwrap();

    let check_all_queries = |c: &Collection| {
        // 1. Old overwritten value filter excludes overwritten docs, includes non-overwritten docs.
        let mut expect_10: Vec<u64> = truth_pop
            .iter()
            .filter_map(|(&id, &v)| (v == Some(10.0)).then_some(id))
            .collect();
        expect_10.sort_unstable();
        assert_eq!(
            c.resolve_filter_doc_ids(&Filter::Eq("pop".into(), ScalarValue::Float(10.0)))
                .unwrap(),
            expect_10
        );

        // 2. Range filter + Null check.
        let mut expect_gt_70: Vec<u64> = truth_pop
            .iter()
            .filter_map(|(&id, &v)| v.is_some_and(|x| x > 70.0).then_some(id))
            .collect();
        expect_gt_70.sort_unstable();
        assert_eq!(
            c.resolve_filter_doc_ids(&Filter::Gt("pop".into(), ScalarValue::Float(70.0)))
                .unwrap(),
            expect_gt_70
        );
        assert_eq!(
            c.resolve_filter_doc_ids(&Filter::IsNull("pop".into()))
                .unwrap(),
            vec![5]
        );

        // 3. ArrayContains on StringArray + mixed filter.
        let mut expect_updated: Vec<u64> = truth_labels
            .iter()
            .filter_map(|(&id, ls)| ls.contains(&"updated".to_string()).then_some(id))
            .collect();
        expect_updated.sort_unstable();
        assert_eq!(
            c.resolve_filter_doc_ids(&Filter::Contains(
                "labels".into(),
                ScalarValue::String("updated".into())
            ))
            .unwrap(),
            expect_updated
        );
        let mixed = c
            .resolve_filter_doc_ids(&Filter::And(vec![
                Filter::Eq("cat".into(), ScalarValue::String("a".into())),
                Filter::Gte("pop".into(), ScalarValue::Float(77.0)),
            ]))
            .unwrap();
        let mut expect_mixed: Vec<u64> = truth_pop
            .iter()
            .filter_map(|(&id, &v)| (id % 3 == 1 && v.is_some_and(|x| x >= 77.0)).then_some(id))
            .collect();
        expect_mixed.sort_unstable();
        assert_eq!(mixed, expect_mixed);

        // 4. ORDER BY pop DESC + ORDER BY pop ASC with NullsOrder::First
        let top_desc = c
            .order_by(
                &[OrderBySpec {
                    attr: "pop".into(),
                    direction: SortDirection::Desc,
                    nulls: NullsOrder::Last,
                }],
                None,
                5,
            )
            .unwrap();
        let mut expected_desc: Vec<(u64, f64)> = truth_pop
            .iter()
            .filter_map(|(&id, &v)| v.map(|x| (id, x)))
            .collect();
        expected_desc.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        assert_eq!(
            top_desc.iter().map(|r| r.id).collect::<Vec<_>>(),
            expected_desc.iter().take(5).map(|x| x.0).collect::<Vec<_>>()
        );

        let top_nulls_first = c
            .order_by(
                &[OrderBySpec {
                    attr: "pop".into(),
                    direction: SortDirection::Asc,
                    nulls: NullsOrder::First,
                }],
                None,
                3,
            )
            .unwrap();
        assert_eq!(top_nulls_first[0].id, 5);

        // 5. Facets: unfiltered (global 0x06 counts) & filtered (Strategy 4 postings / Strategy 3).
        let specs = [
            FacetSpec::terms("pop").with_limit(20),
            FacetSpec::stats("pop").with_alias("pop:stats"),
            FacetSpec::ranges(
                "pop",
                vec![
                    FacetRange::below(50.0).with_label("low"),
                    FacetRange::from_value(50.0).with_label("high"),
                ],
            )
            .with_alias("pop:range"),
        ];
        let resp_all = c.facet(None, &specs).unwrap();
        let stats_res = resp_all.stats("pop:stats").unwrap();
        assert_eq!(stats_res.count, 47);
        assert_eq!(stats_res.max, Some(ScalarValue::Float(999.0)));

        let resp_filt = c
            .facet(
                Some(&Filter::Eq("cat".into(), ScalarValue::String("a".into()))),
                &[FacetSpec::terms("pop").with_limit(20)],
            )
            .unwrap();
        let term_sum: u64 = resp_filt
            .terms("pop")
            .unwrap()
            .buckets
            .iter()
            .map(|b| b.count)
            .sum();
        let expect_a_non_null = truth_pop
            .iter()
            .filter(|(id, v)| **id % 3 == 1 && v.is_some())
            .count() as u64;
        assert_eq!(term_sum, expect_a_non_null);

        // 6. RankBy with Attribute / Saturate / Decay + BM25 + Vector Search
        let rank_hits = c
            .query(
                &RankBy::Sum(vec![
                    RankBy::Bm25 {
                        attr: "title".into(),
                        query: "vector".into(),
                        params: None,
                    },
                    RankBy::Saturate {
                        attr: "pop".into(),
                        midpoint: 100.0,
                        exponent: 1.0,
                        missing: 0.0,
                    },
                ]),
                Some(&Filter::Eq("cat".into(), ScalarValue::String("c".into()))),
                5,
            )
            .unwrap();
        assert!(!rank_hits.is_empty());
        assert_eq!(rank_hits[0].id, 48);

        let simd_hits = c
            .query(
                &RankBy::Decay {
                    attr: "pop".into(),
                    origin: 999.0,
                    midpoint: 50.0,
                    exponent: 1.0,
                    mode: DecayMode::Symmetric,
                    missing: 0.0,
                },
                None,
                3,
            )
            .unwrap();
        assert_eq!(simd_hits[0].id, 48);

        let vec_hits = c
            .search(
                &vec4(48.0, 6.0),
                SearchOptions::new(3, 16),
                Some(&Filter::Gt("pop".into(), ScalarValue::Float(500.0))),
            )
            .unwrap();
        assert_eq!(vec_hits.len(), 1);
        assert_eq!(vec_hits[0].id, 48);
    };

    check_all_queries(&col);
    col.verify_invariants().unwrap();

    // maintenance() compacts eligible segments; merge operands fold into base values
    // and every query must still agree with the oracle.
    let _mstats = col.maintenance(MaintenanceOptions::default()).unwrap();
    check_all_queries(&col);

    // Force RocksDB compaction so merge operands fold permanently, then re-check.
    col.storage().compact_range_all().unwrap();
    check_all_queries(&col);
    col.verify_invariants().unwrap();
}

#[test]
fn column_ingest_new_field_via_reconcile_and_existing_field() {
    let dir = TempDir::new().unwrap();
    let base_cfg = || {
        CollectionConfig::without_vectors()
            .with_seal_rows(8)
            .with_attribute("cat", AttributeType::String, true)
    };
    let mut col = Collection::open(dir.path(), base_cfg()).unwrap();
    let docs: Vec<Document> = (1..=24)
        .map(|i| {
            let mut attrs = Attributes::new();
            attrs.insert(
                "cat".into(),
                AttributeValue::String(if i % 2 == 0 { "even".into() } else { "odd".into() }),
            );
            Document {
                id: i,
                embedding: None,
                attributes: attrs,
            }
        })
        .collect();
    col.upsert_batch(&docs).unwrap();
    drop(col);

    // Reopen with a brand-new attribute: existing rows read it as Null until populated.
    let cfg2 = base_cfg().with_attribute("extra", AttributeType::Int, true);
    let mut col = Collection::open(dir.path(), cfg2).unwrap();
    assert!(!col.get(1).unwrap().unwrap().attributes.contains_key("extra"));

    // Bulk-ingest the new field across sealed + open segments.
    let job = col
        .column_ingest()
        .column("extra")
        .mode(ColumnWriteMode::Replace)
        .from_pairs((1..=24u64).map(|i| (i, AttributeValue::Int((i * 10) as i64))))
        .build()
        .unwrap();
    let stats = col.publish_columns(job).unwrap();
    assert_eq!(stats.matched_rows, 24);
    assert_eq!(
        col.get(7).unwrap().unwrap().attributes.get("extra"),
        Some(&AttributeValue::Int(70))
    );
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::Gt("extra".into(), ScalarValue::Int(200)))
            .unwrap(),
        vec![21, 22, 23, 24]
    );
    col.verify_invariants().unwrap();

    // Point updates and Merge-mode ingest on the same (now existing) field.
    col.set_columns(
        3,
        [("extra".to_string(), AttributeValue::Int(999))]
            .into_iter()
            .collect(),
    )
    .unwrap();
    assert_eq!(
        col.get(3).unwrap().unwrap().attributes.get("extra"),
        Some(&AttributeValue::Int(999))
    );
    let job = col
        .column_ingest()
        .column("extra")
        .mode(ColumnWriteMode::Merge)
        .from_pairs([(5u64, AttributeValue::Int(555))])
        .build()
        .unwrap();
    col.publish_columns(job).unwrap();
    assert_eq!(
        col.get(5).unwrap().unwrap().attributes.get("extra"),
        Some(&AttributeValue::Int(555))
    );
    assert_eq!(
        col.get(3).unwrap().unwrap().attributes.get("extra"),
        Some(&AttributeValue::Int(999)),
        "Merge must preserve omitted rows"
    );

    // Replace on the new field clears omitted rows.
    let job = col
        .column_ingest()
        .column("extra")
        .mode(ColumnWriteMode::Replace)
        .from_pairs([(5u64, AttributeValue::Int(1))])
        .build()
        .unwrap();
    col.publish_columns(job).unwrap();
    assert!(!col.get(3).unwrap().unwrap().attributes.contains_key("extra"));
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::IsNotNull("extra".into()))
            .unwrap(),
        vec![5]
    );
    col.verify_invariants().unwrap();

    // FTS attributes are rejected by both bulk ingest and point writes.
    let fts_cfg = base_cfg()
        .with_attribute("extra", AttributeType::Int, true)
        .with_fts_attribute(
            "body",
            AttributeType::String,
            false,
            FullTextSearchConfig::default(),
        );
    drop(col);
    let mut col = Collection::open(dir.path(), fts_cfg).unwrap();
    let err = col
        .column_ingest()
        .column("body")
        .from_pairs([(1u64, AttributeValue::String("x".into()))])
        .build()
        .unwrap_err();
    assert!(matches!(err, TreeError::InvalidSchema(_)));
    let err = col
        .set_columns(
            1,
            [("body".to_string(), AttributeValue::String("x".into()))]
                .into_iter()
                .collect(),
        )
        .unwrap_err();
    assert!(matches!(err, TreeError::InvalidSchema(_)));
}

#[test]
fn column_ingest_and_point_updates_keep_bsi_consistent() {
    let dir = TempDir::new().unwrap();
    let cfg = CollectionConfig::without_vectors()
        .with_seal_rows(16)
        .with_bit_sliced_index(true)
        .with_attribute("score", AttributeType::Int, true);
    let mut col = Collection::open(dir.path(), cfg).unwrap();

    let docs: Vec<Document> = (1..=40)
        .map(|i| {
            let mut attrs = Attributes::new();
            attrs.insert("score".into(), AttributeValue::Int((i % 7) as i64));
            Document {
                id: i,
                embedding: None,
                attributes: attrs,
            }
        })
        .collect();
    col.upsert_batch(&docs).unwrap();
    col.seal().unwrap();
    col.verify_invariants().unwrap();

    // Bulk-replace score on sealed segments: BSI chunks must be rebuilt.
    let job = col
        .column_ingest()
        .column("score")
        .mode(ColumnWriteMode::Replace)
        .from_pairs((1..=40u64).map(|i| (i, AttributeValue::Int((i % 5) as i64))))
        .build()
        .unwrap();
    col.publish_columns(job).unwrap();
    let expect: Vec<u64> = (1..=40u64).filter(|i| i % 5 == 3).collect();
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::Eq("score".into(), ScalarValue::Int(3)))
            .unwrap(),
        expect
    );
    let expect_range: Vec<u64> = (1..=40u64).filter(|i| (i % 5) >= 3).collect();
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::Gte("score".into(), ScalarValue::Int(3)))
            .unwrap(),
        expect_range
    );
    col.verify_invariants().unwrap();

    // Point-update one sealed row: existing BSI chunk must refresh.
    col.set_columns(
        1,
        [("score".to_string(), AttributeValue::Int(100))]
            .into_iter()
            .collect(),
    )
    .unwrap();
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::Gt("score".into(), ScalarValue::Int(50)))
            .unwrap(),
        vec![1]
    );
    col.verify_invariants().unwrap();

    // Brand-new numeric field on sealed segments: publish builds the missing BSI.
    let cfg2 = CollectionConfig::without_vectors()
        .with_seal_rows(16)
        .with_bit_sliced_index(true)
        .with_attribute("score", AttributeType::Int, true)
        .with_attribute("boost", AttributeType::Float, true);
    drop(col);
    let mut col = Collection::open(dir.path(), cfg2).unwrap();
    let job = col
        .column_ingest()
        .column("boost")
        .mode(ColumnWriteMode::Replace)
        .from_pairs((1..=40u64).map(|i| (i, AttributeValue::Float(i as f64))))
        .build()
        .unwrap();
    col.publish_columns(job).unwrap();
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::Lt("boost".into(), ScalarValue::Float(3.0)))
            .unwrap(),
        vec![1, 2]
    );
    col.verify_invariants().unwrap();
}

#[test]
fn column_ingest_bsi_backfills_all_chunks_of_multi_chunk_segment() {
    use izzydb::bsi_codec::{BSI_BASE_PLANE, BSI_PRESENT_PLANE};

    let dir = TempDir::new().unwrap();
    let base_cfg = || {
        CollectionConfig::without_vectors()
            .with_seal_rows(100_000)
            .with_bit_sliced_index(true)
            .with_attribute("cat", AttributeType::String, true)
    };
    // One full 65,536-row BSI chunk plus 4 rows in chunk 1, in a single segment.
    let total: u64 = 65_540;
    {
        let mut col = Collection::open(dir.path(), base_cfg()).unwrap();
        let mut next = 1u64;
        while next <= total {
            let end = (next + 5_000).min(total + 1);
            let docs: Vec<Document> = (next..end)
                .map(|i| {
                    let mut attrs = Attributes::new();
                    attrs.insert("cat".into(), AttributeValue::String("x".into()));
                    Document {
                        id: i,
                        embedding: None,
                        attributes: attrs,
                    }
                })
                .collect();
            col.upsert_batch(&docs).unwrap();
            next = end;
        }
        col.seal().unwrap();
    }

    // Brand-new numeric field, touched only in chunk 1 (the last 4 docs). Publish
    // must backfill chunk 0 as well, or load_bsi_segment would fall back to
    // postings for the whole segment.
    let cfg2 = base_cfg().with_attribute("boost", AttributeType::Float, true);
    let mut col = Collection::open(dir.path(), cfg2).unwrap();
    let job = col
        .column_ingest()
        .column("boost")
        .mode(ColumnWriteMode::Merge)
        .from_pairs((65_537..=total).map(|i| (i, AttributeValue::Float(i as f64 % 100.0))))
        .build()
        .unwrap();
    col.publish_columns(job).unwrap();

    let boost_id = col.schema().get_by_name("boost").unwrap().id;
    for chunk in [0u32, 1] {
        assert!(
            col.storage()
                .get_bsi_plane(0, boost_id, chunk, BSI_BASE_PLANE)
                .unwrap()
                .is_some(),
            "chunk {chunk} base plane must be backfilled"
        );
        assert!(
            col.storage()
                .get_bsi_plane(0, boost_id, chunk, BSI_PRESENT_PLANE)
                .unwrap()
                .is_some(),
            "chunk {chunk} present plane must be backfilled"
        );
    }
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::Gt("boost".into(), ScalarValue::Float(39.0)))
            .unwrap(),
        vec![65_540]
    );
    col.verify_invariants().unwrap();
}

#[test]
fn column_ingest_job_rejects_publish_into_different_collection() {
    let dir_a = TempDir::new().unwrap();
    let dir_b = TempDir::new().unwrap();
    let mut col_a = Collection::open(dir_a.path(), test_config(16)).unwrap();
    let mut col_b = Collection::open(dir_b.path(), test_config(16)).unwrap();
    col_a.upsert_batch(&[make_inline_doc(1, "alpha", "alpha", 1.0)]).unwrap();
    col_b.upsert_batch(&[make_inline_doc(1, "alpha", "alpha", 1.0)]).unwrap();

    let job = col_a
        .column_ingest()
        .column("pop")
        .from_pairs([(1, AttributeValue::Float(9.0))])
        .build()
        .unwrap();
    let err = col_b.publish_columns(job).unwrap_err();
    assert!(matches!(err, TreeError::InvalidConfig(_)), "got {err:?}");
    // The rejected publish must not have modified the target collection.
    assert!(!col_b.get(1).unwrap().unwrap().attributes.contains_key("pop"));
    col_b.verify_invariants().unwrap();
}

#[test]
fn document_attribute_inplace_updates_preserve_rowid_and_queries() {
    let dir = TempDir::new().unwrap();
    let cfg = test_config(8).with_bit_sliced_index(true);
    let mut col = Collection::open(dir.path(), cfg.clone()).unwrap();

    // 20 docs across sealed (8+8) and open (4) segments.
    let docs: Vec<Document> = (1..=20u64)
        .map(|i| {
            let mut d = make_inline_doc(
                i,
                if i % 2 == 0 { "even" } else { "odd" },
                if i == 3 { "zebras" } else { "plain" },
                i as f32,
            );
            d.attributes
                .insert("pop".into(), AttributeValue::Float(i as f64));
            d.attributes
                .insert("rank_i".into(), AttributeValue::Int(i as i64));
            d
        })
        .collect();
    col.upsert_batch(&docs).unwrap();
    let rows_before: HashMap<u64, izzydb::RowId> = (1..=20u64)
        .map(|i| (i, col.storage().get_id_map(i).unwrap().unwrap()))
        .collect();
    let stale_before = col
        .verify_ann_invariants()
        .unwrap()
        .unwrap()
        .stale_rows;

    // patch (sealed doc 1), patch_batch (sealed doc 2 + open doc 19),
    // update_by_filter (cat == odd), same-vector upsert (sealed doc 4),
    // upsert_batch (open doc 20 + sealed doc 5, same vectors).
    col.patch(
        1,
        DocumentPatch::new().with_attribute("pop", AttributeValue::Float(100.0)),
    )
    .unwrap();
    col.patch_batch(&[
        (
            2,
            DocumentPatch::new().with_attribute("cat", AttributeValue::String("patched".into())),
        ),
        (
            19,
            DocumentPatch::new().with_attribute("pop", AttributeValue::Float(119.0)),
        ),
    ])
    .unwrap();
    let n = col
        .update_by_filter(
            &Filter::Eq("cat".into(), ScalarValue::String("odd".into())),
            &DocumentPatch::new().with_attribute("rank_i", AttributeValue::Int(500)),
        )
        .unwrap();
    assert_eq!(n, 10);
    // Doc 4: same embedding as inserted (vec4(4, 4 % 7)), same FTS title.
    col.upsert(4, Some(&vec4(4.0, 4.0)), {
        let mut a = Attributes::new();
        a.insert("cat".into(), AttributeValue::String("even".into()));
        a.insert("title".into(), AttributeValue::String("plain".into()));
        a.insert("pop".into(), AttributeValue::Float(104.0));
        a.insert("rank_i".into(), AttributeValue::Int(44));
        a
    })
    .unwrap();
    col.upsert_batch(&[
        {
            let mut a = Attributes::new();
            a.insert("cat".into(), AttributeValue::String("even".into()));
            a.insert("title".into(), AttributeValue::String("plain".into()));
            a.insert("pop".into(), AttributeValue::Float(120.0));
            a.insert("rank_i".into(), AttributeValue::Int(20));
            Document {
                id: 20,
                embedding: Some(vec4(20.0, 6.0)),
                attributes: a,
            }
        },
        {
            let mut a = Attributes::new();
            a.insert("cat".into(), AttributeValue::String("odd".into()));
            a.insert("title".into(), AttributeValue::String("plain".into()));
            a.insert("pop".into(), AttributeValue::Float(105.0));
            a.insert("rank_i".into(), AttributeValue::Int(55));
            Document {
                id: 5,
                embedding: Some(vec4(5.0, 5.0)),
                attributes: a,
            }
        },
    ])
    .unwrap();

    for id in [1u64, 2, 4, 5, 19, 20] {
        assert_eq!(
            col.storage().get_id_map(id).unwrap(),
            Some(rows_before[&id]),
            "doc {id} must stay in place"
        );
    }
    // Untouched docs also unchanged; odd docs got rank_i=500 via update_by_filter in place.
    assert_eq!(
        col.storage().get_id_map(3).unwrap(),
        Some(rows_before[&3])
    );
    assert_eq!(
        col.get(3).unwrap().unwrap().attributes.get("rank_i"),
        Some(&AttributeValue::Int(500))
    );
    assert_eq!(
        col.verify_ann_invariants().unwrap().unwrap().stale_rows,
        stale_before
    );

    let check_queries = |c: &Collection| {
        assert_eq!(
            c.resolve_filter_doc_ids(&Filter::Eq(
                "pop".into(),
                ScalarValue::Float(100.0)
            ))
            .unwrap(),
            vec![1]
        );
        assert_eq!(
            c.resolve_filter_doc_ids(&Filter::Gt("pop".into(), ScalarValue::Float(118.0)))
                .unwrap(),
            vec![19, 20]
        );
        // BSI / range on rank_i (sealed segments): odd docs are 500, except
        // doc 5 which was same-vector upserted afterwards with rank_i=55.
        let expect_500: Vec<u64> = (1..=20u64)
            .filter(|i| i % 2 == 1 && *i != 5)
            .collect();
        assert_eq!(
            c.resolve_filter_doc_ids(&Filter::Eq("rank_i".into(), ScalarValue::Int(500)))
                .unwrap(),
            expect_500
        );
        let top = c.order_by(&[OrderBySpec::desc("pop")], None, 2).unwrap();
        assert_eq!(top.iter().map(|r| r.id).collect::<Vec<_>>(), vec![20, 19]);
        let facet = c
            .facet(
                None,
                &[FacetSpec::terms("cat").with_limit(10)],
            )
            .unwrap();
        let patched_count = facet
            .terms("cat")
            .unwrap()
            .buckets
            .iter()
            .find(|b| b.value == ScalarValue::String("patched".into()))
            .map(|b| b.count)
            .unwrap_or(0);
        assert_eq!(patched_count, 1);
        let grouped = c
            .group_by(
                None,
                &GroupAggregateSpec::new(
                    vec!["cat".into()],
                    vec![AggregateSpec::count()],
                ),
            )
            .unwrap();
        let patched_group = grouped
            .groups
            .iter()
            .find(|g| g.key == vec![ScalarValue::String("patched".into())])
            .expect("patched group");
        assert_eq!(
            patched_group.aggregates.get("count"),
            Some(&AggregateValue::Count(1))
        );
        // Vector search still finds doc 1 by its unchanged embedding.
        let hits = c.search(&vec4(1.0, 1.0), SearchOptions::new(3, 8), None).unwrap();
        assert_eq!(hits[0].id, 1);
        // BM25 still matches the untouched FTS attribute on doc 3.
        let bm25 = c
            .query(
                &RankBy::Bm25 {
                    attr: "title".into(),
                    query: "zebras".into(),
                    params: None,
                },
                None,
                5,
            )
            .unwrap();
        assert_eq!(bm25.iter().map(|h| h.id).collect::<Vec<_>>(), vec![3]);
    };
    check_queries(&col);
    col.verify_invariants().unwrap();

    // Merge operands fold under RocksDB compaction; queries + RowIds unchanged.
    col.storage().compact_range_all().unwrap();
    check_queries(&col);
    for id in [1u64, 2, 4, 5, 19, 20] {
        assert_eq!(col.storage().get_id_map(id).unwrap(), Some(rows_before[&id]));
    }
    col.verify_invariants().unwrap();
    drop(col);

    // Reopen preserves in-place values.
    let col = Collection::open(dir.path(), cfg).unwrap();
    check_queries(&col);
    assert_eq!(
        col.get(1).unwrap().unwrap().attributes.get("pop"),
        Some(&AttributeValue::Float(100.0))
    );
    col.verify_invariants().unwrap();
}

#[test]
fn document_attribute_mixed_batches_and_seal_then_inplace() {
    // Same DocId twice in one batch: in-place -> in-place.
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(dir.path(), test_config(8)).unwrap();
    let mut d1 = make_inline_doc(1, "books", "rust", 1.0);
    d1.attributes.insert("pop".into(), AttributeValue::Float(10.0));
    col.upsert_batch(&[d1]).unwrap();
    let row0 = col.storage().get_id_map(1).unwrap().unwrap();

    col.patch_batch(&[
        (
            1,
            DocumentPatch::new().with_attribute("pop", AttributeValue::Float(111.0)),
        ),
        (
            1,
            DocumentPatch::new().with_attribute("pop", AttributeValue::Float(122.0)),
        ),
    ])
    .unwrap();
    assert_eq!(col.storage().get_id_map(1).unwrap(), Some(row0));
    assert_eq!(
        col.get(1).unwrap().unwrap().attributes.get("pop"),
        Some(&AttributeValue::Float(122.0))
    );

    // In-place -> CoW (second patch changes the vector).
    col.patch_batch(&[
        (
            1,
            DocumentPatch::new().with_attribute("pop", AttributeValue::Float(133.0)),
        ),
        (
            1,
            DocumentPatch::new()
                .with_embedding(vec4(9.0, 9.0))
                .with_attribute("pop", AttributeValue::Float(144.0)),
        ),
    ])
    .unwrap();
    let row_cow = col.storage().get_id_map(1).unwrap().unwrap();
    assert_ne!(row_cow, row0);
    assert_eq!(
        col.get(1).unwrap().unwrap().attributes.get("pop"),
        Some(&AttributeValue::Float(144.0))
    );
    assert_eq!(
        col.get(1).unwrap().unwrap().attributes.get("cat"),
        Some(&AttributeValue::String("books".into()))
    );

    // CoW -> in-place (first patch changes the vector, second is attribute-only).
    col.patch_batch(&[
        (
            1,
            DocumentPatch::new()
                .with_embedding(vec4(8.0, 8.0))
                .with_attribute("pop", AttributeValue::Float(155.0)),
        ),
        (
            1,
            DocumentPatch::new().with_attribute("pop", AttributeValue::Float(166.0)),
        ),
    ])
    .unwrap();
    let row_cow2 = col.storage().get_id_map(1).unwrap().unwrap();
    assert_ne!(row_cow2, row_cow);
    assert_eq!(
        col.get(1).unwrap().unwrap().attributes.get("pop"),
        Some(&AttributeValue::Float(166.0))
    );
    col.verify_invariants().unwrap();
    drop(col);

    // Seal-then-in-place within one transaction (BSI enabled): the batch
    // seals seg 0 (docs 3,4 fill it), then same-vector-upserts doc 1 in place.
    let dir2 = TempDir::new().unwrap();
    let cfg2 = test_config(4).with_bit_sliced_index(true);
    let mut col = Collection::open(dir2.path(), cfg2).unwrap();
    let mut d1 = make_inline_doc(1, "books", "rust", 1.0);
    d1.attributes.insert("pop".into(), AttributeValue::Float(10.0));
    d1.attributes.insert("rank_i".into(), AttributeValue::Int(1));
    col.upsert_batch(&[d1, make_inline_doc(2, "music", "jazz", 2.0)])
        .unwrap();
    let row1 = col.storage().get_id_map(1).unwrap().unwrap();

    let upsert_doc = |id: u64, cat: &str, title: &str, x: f32, pop: f64| {
        let mut a = Attributes::new();
        a.insert("cat".into(), AttributeValue::String(cat.into()));
        a.insert("title".into(), AttributeValue::String(title.into()));
        a.insert("pop".into(), AttributeValue::Float(pop));
        if id == 1 {
            a.insert("rank_i".into(), AttributeValue::Int(1));
        }
        Document {
            id,
            embedding: Some(vec4(x, (id % 7) as f32)),
            attributes: a,
        }
    };
    col.upsert_batch(&[
        upsert_doc(3, "a", "t3", 3.0, 3.0),
        upsert_doc(4, "a", "t4", 4.0, 4.0), // fills seg 0 to seal_rows=4 -> seals
        // Same vector/title for doc 1, pop changed: in-place on just-sealed seg.
        upsert_doc(1, "books", "rust", 1.0, 999.0),
        upsert_doc(5, "a", "t5", 5.0, 5.0),
    ])
    .unwrap();

    assert_eq!(col.storage().get_id_map(1).unwrap(), Some(row1));
    assert_eq!(
        col.get(1).unwrap().unwrap().attributes.get("pop"),
        Some(&AttributeValue::Float(999.0))
    );
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::Gt("pop".into(), ScalarValue::Float(900.0)))
            .unwrap(),
        vec![1]
    );
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::Eq("pop".into(), ScalarValue::Float(10.0)))
            .unwrap(),
        Vec::<u64>::new()
    );
    col.verify_invariants().unwrap();
    col.storage().compact_range_all().unwrap();
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::Gt("pop".into(), ScalarValue::Float(900.0)))
            .unwrap(),
        vec![1]
    );
    col.verify_invariants().unwrap();
}
