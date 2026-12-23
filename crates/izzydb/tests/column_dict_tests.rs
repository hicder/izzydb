//! Dictionary-encoded `cf_columns` String columns: seal/deferred/compaction parity, in-place
//! mutations, adaptive raw fallback, query pushdown, and invariant verification.

use std::collections::{BTreeMap, HashMap};

use izzydb::codec::{
    COLUMN_DICT_KEY_BIT, column_key, column_dict_key, is_column_dict_key, SegmentState,
};
use izzydb::facet::FacetSpec;
use izzydb::{
    AggregateSpec, AttributeConfig, AttributeType, AttributeValue, Attributes, Collection,
    CollectionConfig, ColumnWriteMode, DistanceMetric, DocId, Document,
    Filter, FullTextSearchConfig, GroupAggregateSpec, HybridSearchOptions, MaintenanceOptions,
    OrderBySpec, RankBy, ScalarValue, SearchOptions, SegmentConfig, TreeConfig,
};
use tempfile::TempDir;

const CAT_ATTR_ID: u16 = 0;

fn vectorless_config(seal_rows: u32, defer_column_build: bool) -> CollectionConfig {
    CollectionConfig::without_vectors()
        .with_segment_config(SegmentConfig {
            seal_rows,
            defer_column_build,
        })
        .with_attribute_config(
            AttributeConfig::new("cat", AttributeType::String)
                .filterable(true)
                .with_dictionary(true),
        )
        .with_attribute_config(
            AttributeConfig::new("tag", AttributeType::String)
                .filterable(false)
                .with_dictionary(true),
        )
        .with_attribute("raw", AttributeType::String, true)
        .with_attribute("score", AttributeType::Float, true)
        .with_attribute("pop", AttributeType::Int, true)
}

fn vector_config(seal_rows: u32) -> CollectionConfig {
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
        .with_attribute_config(
            AttributeConfig::new("cat", AttributeType::String)
                .filterable(true)
                .with_dictionary(true),
        )
        .with_attribute("raw", AttributeType::String, true)
        .with_attribute("score", AttributeType::Float, true)
        .with_fts_attribute(
            "body",
            AttributeType::String,
            false,
            FullTextSearchConfig::default(),
        )
}

fn make_doc(i: u64, tag: Option<&str>) -> Document {
    let cats = ["alpha", "beta", "gamma", "delta", "epsilon"];
    let tags = ["t0", "t1", "t2", "t3"];
    let mut attrs = Attributes::new();
    if !i.is_multiple_of(7) {
        attrs.insert("cat".into(), cats[(i as usize) % cats.len()].into());
    }
    let tag_value = tag.unwrap_or(tags[(i as usize) % tags.len()]);
    if !i.is_multiple_of(5) {
        attrs.insert("tag".into(), tag_value.into());
    }
    attrs.insert("raw".into(), format!("raw-{}", i % 4).into());
    attrs.insert("score".into(), ((i % 19) as f64 * 0.5).into());
    if !i.is_multiple_of(6) {
        attrs.insert("pop".into(), ((i % 11) as i64 - 3).into());
    }
    Document {
        id: i,
        embedding: None,
        attributes: attrs,
    }
}

fn eval_oracle(doc: &Document, filter: &Filter) -> bool {
    let get = |attr: &str| doc.attributes.get(attr);
    match filter {
        Filter::And(ch) => ch.iter().all(|c| eval_oracle(doc, c)),
        Filter::Or(ch) => ch.iter().any(|c| eval_oracle(doc, c)),
        Filter::Not(c) => !eval_oracle(doc, c),
        Filter::IsNull(a) => !matches!(get(a), Some(v) if !matches!(v, AttributeValue::Null)),
        Filter::IsNotNull(a) => matches!(get(a), Some(v) if !matches!(v, AttributeValue::Null)),
        Filter::Eq(a, v) => match (get(a), v) {
            (Some(AttributeValue::String(s)), ScalarValue::String(t)) => s == t,
            (Some(AttributeValue::Float(x)), ScalarValue::Float(y)) => x == y,
            (Some(AttributeValue::Int(x)), ScalarValue::Int(y)) => x == y,
            _ => false,
        },
        Filter::NotEq(a, v) => !eval_oracle(doc, &Filter::Eq(a.clone(), v.clone())),
        Filter::In(a, vals) => vals
            .iter()
            .any(|v| eval_oracle(doc, &Filter::Eq(a.clone(), v.clone()))),
        Filter::NotIn(a, vals) => !vals
            .iter()
            .any(|v| eval_oracle(doc, &Filter::Eq(a.clone(), v.clone()))),
        Filter::Lt(a, v) => cmp_oracle(doc, a, v).is_some_and(|o| o == std::cmp::Ordering::Less),
        Filter::Lte(a, v) => {
            cmp_oracle(doc, a, v).is_some_and(|o| o != std::cmp::Ordering::Greater)
        }
        Filter::Gt(a, v) => cmp_oracle(doc, a, v).is_some_and(|o| o == std::cmp::Ordering::Greater),
        Filter::Gte(a, v) => {
            cmp_oracle(doc, a, v).is_some_and(|o| o != std::cmp::Ordering::Less)
        }
        other => panic!("unsupported oracle filter {other:?}"),
    }
}

fn cmp_oracle(doc: &Document, attr: &str, rhs: &ScalarValue) -> Option<std::cmp::Ordering> {
    match (doc.attributes.get(attr), rhs) {
        (Some(AttributeValue::String(s)), ScalarValue::String(t)) => Some(s.cmp(t)),
        (Some(AttributeValue::Float(x)), ScalarValue::Float(y)) => Some(x.total_cmp(y)),
        (Some(AttributeValue::Int(x)), ScalarValue::Int(y)) => Some(x.cmp(y)),
        _ => None,
    }
}

fn oracle_ids(oracle: &BTreeMap<DocId, Document>, filter: &Filter) -> Vec<DocId> {
    oracle
        .iter()
        .filter(|(_, d)| eval_oracle(d, filter))
        .map(|(&id, _)| id)
        .collect()
}

fn assert_queries_match_oracle(col: &Collection, oracle: &BTreeMap<DocId, Document>, context: &str) {
    let filters = vec![
        Filter::Eq("cat".into(), "alpha".into()),
        Filter::NotEq("cat".into(), "alpha".into()),
        Filter::In(
            "cat".into(),
            vec!["gamma".into(), ScalarValue::String("epsilon".into())],
        ),
        Filter::NotIn("cat".into(), vec!["gamma".into(), "delta".into()]),
        Filter::Gt("cat".into(), "delta".into()),
        Filter::Gte("cat".into(), "delta".into()),
        Filter::Lt("cat".into(), "gamma".into()),
        Filter::Lte("cat".into(), "gamma".into()),
        Filter::IsNull("cat".into()),
        Filter::IsNotNull("cat".into()),
        Filter::Eq("raw".into(), "raw-2".into()),
        Filter::And(vec![
            Filter::Gt("cat".into(), "beta".into()),
            Filter::Gte("score".into(), 2.5f64.into()),
        ]),
        Filter::Or(vec![
            Filter::Eq("cat".into(), "alpha".into()),
            Filter::IsNull("cat".into()),
        ]),
    ];
    for f in &filters {
        let got = col.resolve_filter_doc_ids(f).unwrap();
        assert_eq!(
            got,
            oracle_ids(oracle, f),
            "{context}: filter {f:?} mismatch"
        );
    }

    // Term facets on dictionary and raw string attributes.
    for attr in ["cat", "raw"] {
        let got = col
            .facet(None, &[FacetSpec::terms(attr).with_limit(1000)])
            .unwrap();
        let mut expected: HashMap<String, u64> = HashMap::new();
        for d in oracle.values() {
            if let Some(AttributeValue::String(s)) = d.attributes.get(attr) {
                *expected.entry(s.clone()).or_default() += 1;
            }
        }
        let actual: HashMap<String, u64> = got
            .terms(attr)
            .unwrap()
            .buckets
            .iter()
            .map(|b| match &b.value {
                ScalarValue::String(s) => (s.clone(), b.count),
                other => panic!("unexpected facet bucket value {other:?}"),
            })
            .collect();
        assert_eq!(actual, expected, "{context}: facet {attr} mismatch");
    }

    // ORDER BY string dictionary column, asc and desc.
    for spec in [OrderBySpec::asc("cat"), OrderBySpec::desc("cat")] {
        let got = col
            .order_by(std::slice::from_ref(&spec), None, oracle.len().max(1))
            .unwrap();
        let mut expected: Vec<(DocId, Option<String>)> = oracle
            .iter()
            .map(|(&id, d)| {
                let v = match d.attributes.get("cat") {
                    Some(AttributeValue::String(s)) => Some(s.clone()),
                    _ => None,
                };
                (id, v)
            })
            .collect();
        let desc = matches!(spec.direction, izzydb::SortDirection::Desc);
        expected.sort_by(|a, b| {
            let ord = match (&a.1, &b.1) {
                (Some(x), Some(y)) => {
                    if desc {
                        y.cmp(x)
                    } else {
                        x.cmp(y)
                    }
                }
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => std::cmp::Ordering::Equal,
            };
            ord.then_with(|| a.0.cmp(&b.0))
        });
        let got_ids: Vec<DocId> = got.iter().map(|r| r.id).collect();
        let want_ids: Vec<DocId> = expected.into_iter().map(|(id, _)| id).collect();
        assert_eq!(got_ids, want_ids, "{context}: order_by {spec:?} mismatch");
    }

    // GROUP BY cat with COUNT(*).
    let spec = GroupAggregateSpec::new(
        vec!["cat".into()],
        vec![AggregateSpec::count(), AggregateSpec::count_present("cat")],
    )
    .with_null_policy(izzydb::GroupNullPolicy::Exclude);
    let got = col.group_by(None, &spec).unwrap();
    let mut expected_groups: HashMap<String, u64> = HashMap::new();
    let mut expected_total = 0u64;
    for d in oracle.values() {
        if let Some(AttributeValue::String(s)) = d.attributes.get("cat") {
            *expected_groups.entry(s.clone()).or_default() += 1;
            expected_total += 1;
        }
    }
    let mut got_groups = HashMap::new();
    for g in &got.groups {
        let ScalarValue::String(k) = &g.key[0] else {
            panic!("unexpected group key {:?}", g.key);
        };
        let count = match g.aggregates.get("count(cat)") {
            Some(izzydb::AggregateValue::Count(c)) => *c,
            other => panic!("unexpected aggregate {other:?}"),
        };
        got_groups.insert(k.clone(), count);
    }
    assert_eq!(got_groups, expected_groups, "{context}: group_by mismatch");
    assert_eq!(got.total_rows, expected_total, "{context}: group_by total_rows");

    // GROUP BY cat with MIN/MAX string aggregates (exercises dictionary code folding).
    let spec = GroupAggregateSpec::new(
        vec!["cat".into()],
        vec![
            AggregateSpec::min("cat"),
            AggregateSpec::max("cat"),
            AggregateSpec::count(),
        ],
    )
    .with_null_policy(izzydb::GroupNullPolicy::Exclude);
    let got = col.group_by(None, &spec).unwrap();
    let mut expected: HashMap<String, (String, String, u64)> = HashMap::new();
    for d in oracle.values() {
        if let Some(AttributeValue::String(s)) = d.attributes.get("cat") {
            expected
                .entry(s.clone())
                .and_modify(|(mn, mx, count)| {
                    if s < mn {
                        *mn = s.clone();
                    }
                    if s > mx {
                        *mx = s.clone();
                    }
                    *count += 1;
                })
                .or_insert((s.clone(), s.clone(), 1));
        }
    }
    let mut actual: HashMap<String, (String, String, u64)> = HashMap::new();
    for g in &got.groups {
        let ScalarValue::String(k) = &g.key[0] else {
            panic!("unexpected group key {:?}", g.key);
        };
        let get_str = |alias: &str| match g.aggregates.get(alias) {
            Some(izzydb::AggregateValue::Min(Some(ScalarValue::String(s))))
            | Some(izzydb::AggregateValue::Max(Some(ScalarValue::String(s)))) => s.clone(),
            other => panic!("unexpected aggregate {alias}: {other:?}"),
        };
        let mn = get_str("min(cat)");
        let mx = get_str("max(cat)");
        let count = match g.aggregates.get("count") {
            Some(izzydb::AggregateValue::Count(c)) => *c,
            other => panic!("unexpected aggregate {other:?}"),
        };
        actual.insert(k.clone(), (mn, mx, count));
    }
    assert_eq!(
        actual, expected,
        "{context}: group_by MIN/MAX string mismatch"
    );
}

fn assert_only_dict_columns(col: &Collection) {
    let mut data_blocks = 0usize;
    let mut dict_keys = 0usize;
    let mut all_dict_blocks = true;
    col.storage()
        .visit_cf_raw("cf_columns", |k, v| {
            assert_eq!(k.len(), 10);
            if is_column_dict_key(k) {
                dict_keys += 1;
            } else {
                data_blocks += 1;
                // Column 0 is `cat`; other stored attributes may be numeric/bool (not String dict).
                let attr = u16::from_be_bytes([k[4], k[5]]);
                if attr == CAT_ATTR_ID {
                    let view = izzydb_storage::column::ColumnBlockView::parse(v)?;
                    if !view.is_dict() {
                        all_dict_blocks = false;
                    }
                }
            }
            Ok(())
        })
        .unwrap();
    assert!(data_blocks > 0, "expected data blocks");
    assert!(dict_keys > 0, "expected dictionary keys");
    assert!(all_dict_blocks, "expected cat blocks to be dictionary-coded");
}

#[test]
fn seal_deferred_and_reopen_parity() {
    let docs: Vec<Document> = (1..=120).map(|i| make_doc(i, None)).collect();
    let oracle: BTreeMap<DocId, Document> = docs
        .iter()
        .map(|d| (d.id, d.clone()))
        .collect();

    // Synchronous seal builds dictionary blocks.
    let dir = TempDir::new().unwrap();
    let cfg = vectorless_config(64, false);
    let mut col = Collection::open(dir.path(), cfg.clone()).unwrap();
    col.upsert_batch(&docs).unwrap();
    col.seal().unwrap();
    col.verify_invariants().unwrap();
    assert_only_dict_columns(&col);
    assert_queries_match_oracle(&col, &oracle, "sealed");

    // Reopen preserves dictionary blocks and query parity.
    drop(col);
    let col = Collection::open(dir.path(), cfg).unwrap();
    col.verify_invariants().unwrap();
    assert_only_dict_columns(&col);
    assert_queries_match_oracle(&col, &oracle, "reopened");

    // Deferred column build builds dictionaries during maintenance().
    let dir2 = TempDir::new().unwrap();
    let cfg2 = vectorless_config(64, true);
    let mut col2 = Collection::open(dir2.path(), cfg2).unwrap();
    col2.upsert_batch(&docs).unwrap();
    col2.seal().unwrap();
    let has_dict_before = {
        let mut found = false;
        col2.storage()
            .visit_cf_raw("cf_columns", |k, _| {
                if is_column_dict_key(k) {
                    found = true;
                }
                Ok(())
            })
            .unwrap();
        found
    };
    assert!(!has_dict_before);
    col2.maintenance(MaintenanceOptions::default()).unwrap();
    col2.verify_invariants().unwrap();
    assert_only_dict_columns(&col2);
    assert_queries_match_oracle(&col2, &oracle, "deferred maintenance");
}

#[test]
fn inplace_mutations_unsorted_append_null_clear_and_overflow() {
    let dir = TempDir::new().unwrap();
    let cfg = vectorless_config(512, false);
    let mut col = Collection::open(dir.path(), cfg).unwrap();
    let mut docs: Vec<Document> = (1..=320).map(|i| make_doc(i, None)).collect();
    for d in docs.iter_mut() {
        if let Some(AttributeValue::String(s)) = d.attributes.get("cat")
            && s == "epsilon"
        {
            d.attributes.insert("cat".into(), "dzeta".into());
        }
    }
    let mut oracle: BTreeMap<DocId, Document> = docs
        .iter()
        .map(|d| (d.id, d.clone()))
        .collect();
    col.upsert_batch(&docs).unwrap();
    col.seal().unwrap();
    col.verify_invariants().unwrap();

    // Append a new unseen string out of sorted order via set_columns -> dictionary unsorted.
    let new_cat = "aaa-first";
    col.set_columns(3, {
        let mut a = Attributes::new();
        a.insert("cat".into(), new_cat.into());
        a
    })
    .unwrap();
    oracle
        .get_mut(&3)
        .unwrap()
        .attributes
        .insert("cat".into(), new_cat.into());
    col.verify_invariants().unwrap();
    let cat_id = col.schema().get_by_name("cat").unwrap().id;
    col.storage()
        .visit_cf_raw("cf_columns", |k, v| {
            if is_column_dict_key(k) && k[4..6] == cat_id.to_be_bytes() {
                let dict = izzydb_storage::column::ColumnDict::parse(v)?;
                assert!(!dict.is_sorted(), "appending out-of-order string clears sorted flag");
            }
            Ok(())
        })
        .unwrap();
    assert_queries_match_oracle(&col, &oracle, "after unsorted append");

    // patch, update_by_filter, and same-vector upsert all maintain dictionary blocks.
    col.patch(
        5,
        izzydb::DocumentPatch::new().with_attribute("cat", "patched".into()),
    )
    .unwrap();
    oracle
        .get_mut(&5)
        .unwrap()
        .attributes
        .insert("cat".into(), "patched".into());
    let f = Filter::Eq("cat".into(), "beta".into());
    col.update_by_filter(
        &f,
        &izzydb::DocumentPatch::new().with_attribute("cat", "updated".into()),
    )
    .unwrap();
    for d in oracle.values_mut() {
        if eval_oracle(d, &f) {
            d.attributes.insert("cat".into(), "updated".into());
        }
    }
    let mut updated = oracle.get(&9).cloned().unwrap();
    updated.id = 9;
    updated.attributes.insert("cat".into(), "upserted".into());
    col.upsert(9, None, updated.attributes.clone()).unwrap();
    *oracle.get_mut(&9).unwrap() = updated;
    col.verify_invariants().unwrap();
    assert_queries_match_oracle(&col, &oracle, "after inplace paths");

    // Clearing all slots in one block yields a valid empty dictionary block.
    let mut clears: Vec<(DocId, Attributes)> = Vec::new();
    for d in &docs {
        if d.id <= 256 {
            let mut a = Attributes::new();
            a.insert("cat".into(), AttributeValue::Null);
            clears.push((d.id, a));
        }
    }
    col.set_columns_batch(&clears).unwrap();
    for (id, _) in &clears {
        oracle.get_mut(id).unwrap().attributes.remove("cat");
    }
    col.verify_invariants().unwrap();
    {
        let block0 = col
            .storage()
            .get_column_block_pinned(0, cat_id, 0)
            .unwrap()
            .expect("block 0 remains keyed");
        let view = izzydb_storage::column::ColumnBlockView::parse(&block0).unwrap();
        assert_eq!(view.present_count, 0);
        assert_eq!(view.width, 0);
    }
    assert_queries_match_oracle(&col, &oracle, "after clearing block");

    // Overflowing MAX_DICT_BYTES materializes a block raw while other blocks stay dictionary-coded.
    // Use the non-filterable dictionary column `tag` so the huge string is not also stored in the
    // fixed-width ordered zone map.
    let tag_id = col.schema().get_by_name("tag").unwrap().id;
    let huge = "x".repeat(2 * 1024 * 1024 + 16);
    col.set_columns(300, {
        let mut a = Attributes::new();
        a.insert("tag".into(), huge.clone().into());
        a
    })
    .unwrap();
    oracle
        .get_mut(&300)
        .unwrap()
        .attributes
        .insert("tag".into(), huge.clone().into());
    col.verify_invariants().unwrap();
    {
        let block1 = col
            .storage()
            .get_column_block_pinned(0, tag_id, 1)
            .unwrap()
            .expect("block 1 raw block");
        let view1 = izzydb_storage::column::ColumnBlockView::parse(&block1).unwrap();
        assert!(!view1.is_dict(), "overflowed block must materialize raw");
    }
    // Another row in the same raw block still works via the raw path.
    col.set_columns(301, {
        let mut a = Attributes::new();
        a.insert("tag".into(), "raw-block-followup".into());
        a
    })
    .unwrap();
    oracle
        .get_mut(&301)
        .unwrap()
        .attributes
        .insert("tag".into(), "raw-block-followup".into());
    col.verify_invariants().unwrap();
    assert_eq!(
        col.get(300).unwrap().unwrap().attributes.get("tag"),
        Some(&AttributeValue::String(huge.clone())),
    );
    assert_eq!(
        col.get(301).unwrap().unwrap().attributes.get("tag"),
        Some(&AttributeValue::String("raw-block-followup".into())),
    );
    // Reopen persists unsorted dictionary and raw materialized block.
    drop(col);
    let col = Collection::open(dir.path(), vectorless_config(512, false)).unwrap();
    col.verify_invariants().unwrap();
    assert_eq!(
        col.get(300).unwrap().unwrap().attributes.get("tag"),
        Some(&AttributeValue::String(huge)),
    );
    assert_eq!(
        col.get(301).unwrap().unwrap().attributes.get("tag"),
        Some(&AttributeValue::String("raw-block-followup".into())),
    );
}

#[test]
fn publish_merge_and_replace_parity() {
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(dir.path(), vectorless_config(64, false)).unwrap();
    let docs: Vec<Document> = (1..=72).map(|i| make_doc(i, Some("old-tag"))).collect();
    let mut oracle: BTreeMap<DocId, Document> = docs
        .iter()
        .map(|d| (d.id, d.clone()))
        .collect();
    col.upsert_batch(&docs).unwrap();
    col.seal().unwrap();
    col.verify_invariants().unwrap();

    // Merge whole-column publish appends new strings to tagged rows.
    let pairs: Vec<(DocId, AttributeValue)> = (1..=72)
        .filter(|i| i % 3 == 0)
        .map(|i| {
            (
                i,
                AttributeValue::String(format!("merge-tag-{}", i % 4)),
            )
        })
        .collect();
    let pairs_map: HashMap<DocId, AttributeValue> = pairs.iter().cloned().collect();
    let job = col
        .column_ingest()
        .column("tag")
        .mode(ColumnWriteMode::Merge)
        .from_pairs(pairs)
        .build()
        .unwrap();
    col.publish_columns(job).unwrap();
    for (id, val) in &pairs_map {
        oracle
            .get_mut(id)
            .unwrap()
            .attributes
            .insert("tag".into(), val.clone());
    }
    col.verify_invariants().unwrap();
    assert_queries_match_oracle(&col, &oracle, "after publish merge");

    // Replace mode clears omitted rows and writes new values.
    let pairs2: Vec<(DocId, AttributeValue)> = (1..=72)
        .filter(|i| i % 2 == 0)
        .map(|i| (i, AttributeValue::String(format!("replace-{}", i % 3))))
        .collect();
    let pairs2_map: HashMap<DocId, AttributeValue> = pairs2.iter().cloned().collect();
    let job = col
        .column_ingest()
        .column("tag")
        .mode(ColumnWriteMode::Replace)
        .from_pairs(pairs2)
        .build()
        .unwrap();
    col.publish_columns(job).unwrap();
    for d in oracle.values_mut() {
        match pairs2_map.get(&d.id) {
            Some(v) => {
                d.attributes.insert("tag".into(), v.clone());
            }
            None => {
                d.attributes.remove("tag");
            }
        }
    }
    col.verify_invariants().unwrap();
    assert_queries_match_oracle(&col, &oracle, "after publish replace");

    // Reopen persists.
    drop(col);
    let col = Collection::open(dir.path(), vectorless_config(64, false)).unwrap();
    col.verify_invariants().unwrap();
    assert_queries_match_oracle(&col, &oracle, "after reopen");
}

#[test]
fn high_cardinality_raw_fallback_and_compaction() {
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(dir.path(), vectorless_config(32, false)).unwrap();
    let docs: Vec<Document> = (1..=150)
        .map(|i| {
            let mut attrs = Attributes::new();
            attrs.insert("cat".into(), format!("unique-category-{i:04}").into());
            attrs.insert("tag".into(), format!("tag-{i:04}").into());
            attrs.insert("raw".into(), format!("raw-{}", i % 5).into());
            attrs.insert("score".into(), ((i % 13) as f64).into());
            attrs.insert("pop".into(), (i as i64 % 7).into());
            Document {
                id: i,
                embedding: None,
                attributes: attrs,
            }
        })
        .collect();
    let oracle: BTreeMap<DocId, Document> = docs
        .iter()
        .map(|d| (d.id, d.clone()))
        .collect();
    col.upsert_batch(&docs).unwrap();
    col.seal().unwrap();
    col.verify_invariants().unwrap();
    // No dictionary keys for a high-cardinality column chunk.
    let mut any_dict_key = false;
    col.storage()
        .visit_cf_raw("cf_columns", |k, _| {
            if is_column_dict_key(k) {
                any_dict_key = true;
            }
            Ok(())
        })
        .unwrap();
    assert!(!any_dict_key, "high-cardinality chunk should fall back to raw blocks");
    assert_queries_match_oracle(&col, &oracle, "high cardinality raw fallback");

    // Raw blocks accept in-place updates.
    col.set_columns(10, {
        let mut a = Attributes::new();
        a.insert("cat".into(), "raw-updated".into());
        a
    })
    .unwrap();
    let mut updated = oracle.get(&10).unwrap().clone();
    updated.attributes.insert("cat".into(), "raw-updated".into());
    let mut oracle2 = oracle;
    oracle2.insert(10, updated);
    col.verify_invariants().unwrap();
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::Eq("cat".into(), "raw-updated".into()))
            .unwrap(),
        vec![10]
    );

    // Compaction re-encodes rows into a new segment; verify invariants and parity.
    for id in 1..=12 {
        col.delete(id).unwrap();
        oracle2.remove(&id);
    }
    let stats = col.compact(Default::default()).unwrap();
    assert!(stats.segments_forwarded >= 1, "expected compaction of tombstoned segment");
    col.verify_invariants().unwrap();
    assert_queries_match_oracle(&col, &oracle2, "after compaction high cardinality");
}

#[test]
fn compaction_and_multi_chunk_dictionary_encoding() {
    let dir = TempDir::new().unwrap();
    // seal_rows large enough that three manually sealed small segments can merge into a
    // target segment spanning two 65,536-row dictionary chunks.
    let mut col = Collection::open(dir.path(), vectorless_config(131_072, false)).unwrap();
    let cats = ["alpha", "beta", "gamma", "delta"];
    let mut docs: Vec<Document> = Vec::new();
    let total = 66_000u64;
    for i in 0..total {
        let id = i + 1;
        let mut attrs = Attributes::new();
        let cat = cats[(i as usize) % cats.len()];
        attrs.insert("cat".into(), cat.into());
        attrs.insert("raw".into(), format!("raw-{}", i % 7).into());
        attrs.insert("score".into(), ((i % 50) as f64).into());
        if !i.is_multiple_of(11) {
            attrs.insert("pop".into(), (i as i64 % 100).into());
        }
        docs.push(Document {
            id,
            embedding: None,
            attributes: attrs,
        });
        if docs.len() == 22_000 {
            col.upsert_batch(&docs).unwrap();
            docs.clear();
            col.seal().unwrap();
        }
    }
    col.verify_invariants().unwrap();

    let snap = col.segment_snapshot();
    let mut sealed_with_dict = 0usize;
    for (&seg, entry) in &snap.segments {
        if entry.meta.state != SegmentState::Sealed {
            continue;
        }
        let mut has_dict = false;
        col.storage()
            .visit_cf_raw("cf_columns", |k, _| {
                if is_column_dict_key(k) && u32::from_be_bytes(k[0..4].try_into().unwrap()) == seg {
                    has_dict = true;
                }
                Ok(())
            })
            .unwrap();
        if has_dict {
            sealed_with_dict += 1;
        }
    }
    assert!(sealed_with_dict >= 1);

    let stats = col.compact(Default::default()).unwrap();
    assert!(stats.segments_forwarded >= 3, "expected compaction merge");
    col.verify_invariants().unwrap();

    // The compacted target segment spans > 65,536 rows and has at least 2 chunk dictionaries.
    let snap = col.segment_snapshot();
    let target = snap
        .segments
        .iter()
        .find(|(_, e)| e.meta.state == SegmentState::Sealed && e.meta.row_count > 65_536)
        .map(|(&seg, _)| seg)
        .expect("compacted segment > 65,536 rows");
    let cat_id = col.schema().get_by_name("cat").unwrap().id;
    assert!(
        col.storage().get_column_dict(target, cat_id, 0).unwrap().is_some(),
        "chunk 0 dictionary"
    );
    assert!(
        col.storage().get_column_dict(target, cat_id, 1).unwrap().is_some(),
        "chunk 1 dictionary"
    );
    // Query values in the second chunk.
    let f = Filter::And(vec![
        Filter::Eq("cat".into(), "delta".into()),
        Filter::Gte("score".into(), 40.0f64.into()),
    ]);
    let hits = col.resolve_filter_doc_ids(&f).unwrap();
    let expected: Vec<DocId> = (0..total)
        .filter(|&i| cats[(i as usize) % cats.len()] == "delta" && (i % 50) as f64 >= 40.0)
        .map(|i| i + 1)
        .collect();
    assert_eq!(hits, expected);
    assert!(hits.iter().any(|&id| id > 65_536));
}

#[test]
fn dictionary_filter_facets_order_group_and_hybrid_search() {
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(dir.path(), vector_config(32)).unwrap();
    let cats = ["alpha", "beta", "gamma", "delta"];
    let words = ["rust", "vector", "segment", "index"];
    let mut oracle: BTreeMap<DocId, Document> = BTreeMap::new();
    for i in 1..=64u64 {
        let mut attrs = Attributes::new();
        if !i.is_multiple_of(8) {
            attrs.insert("cat".into(), cats[(i as usize) % cats.len()].into());
        }
        attrs.insert("raw".into(), format!("raw-{}", i % 4).into());
        attrs.insert("score".into(), ((i % 9) as f64).into());
        attrs.insert(
            "body".into(),
            format!("{} {}", words[(i as usize) % words.len()], words[(i as usize + 1) % words.len()]).into(),
        );
        let emb = vec![(i % 5) as f32, (i % 3) as f32, 0.1, 0.2];
        col.upsert(i, Some(&emb), attrs.clone()).unwrap();
        let mut cleaned = attrs;
        cleaned.retain(|_, v| !matches!(v, AttributeValue::Null));
        oracle.insert(
            i,
            Document {
                id: i,
                embedding: Some(emb),
                attributes: cleaned,
            },
        );
    }
    col.seal().unwrap();
    col.verify_invariants().unwrap();
    assert_queries_match_oracle(&col, &oracle, "vector collection before search");

    // Filtered vector search using dictionary predicate.
    let filter = Filter::In("cat".into(), vec!["gamma".into(), "delta".into()]);
    let q = vec![1.0f32, 0.5, 0.1, 0.2];
    let opts = SearchOptions::new(5, 16).with_exact_scan_threshold(1000);
    let got = col.search(&q, opts, Some(&filter)).unwrap();
    let expected_ids = oracle_ids(&oracle, &filter);
    assert!(!got.is_empty());
    assert!(got.iter().all(|r| expected_ids.contains(&r.id)));

    // Hybrid search (vector + BM25) with dictionary filter.
    let hybrid = col
        .hybrid_search(
            &q,
            &RankBy::bm25("body", "vector segment"),
            HybridSearchOptions::new(5, SearchOptions::new(5, 16).with_exact_scan_threshold(1000)),
            Some(&filter),
        )
        .unwrap();
    assert!(!hybrid.is_empty());
    assert!(hybrid.iter().all(|r| expected_ids.contains(&r.id)));

    // In-place mutation invalidates dictionary cache and search sees new value.
    col.set_columns(4, {
        let mut a = Attributes::new();
        a.insert("cat".into(), "gamma-new".into());
        a
    })
    .unwrap();
    oracle
        .get_mut(&4)
        .unwrap()
        .attributes
        .insert("cat".into(), "gamma-new".into());
    col.verify_invariants().unwrap();
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::Eq("cat".into(), "gamma-new".into()))
            .unwrap(),
        vec![4]
    );
    let got = col.search(&q, opts, Some(&Filter::Eq("cat".into(), "gamma-new".into()))).unwrap();
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].id, 4);
}

#[test]
fn column_dict_keys_sort_after_blocks_and_use_high_bit() {
    let data = column_key(7, 3, 4095);
    let dict = column_dict_key(7, 3, 0);
    assert_eq!(dict[6] & 0x80, COLUMN_DICT_KEY_BIT.to_be_bytes()[0]);
    assert!(is_column_dict_key(&dict));
    assert!(!is_column_dict_key(&data));
    assert!(dict > data, "dictionary key sorts after all data blocks");
    assert_eq!(u32::from_be_bytes(dict[6..10].try_into().unwrap()), COLUMN_DICT_KEY_BIT);
}

#[test]
fn all_null_chunk_creates_dictionary_on_first_string() {
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(dir.path(), vectorless_config(8, false)).unwrap();
    let docs: Vec<Document> = (1..=8)
        .map(|i| {
            let mut attrs = Attributes::new();
            attrs.insert("raw".into(), format!("raw-{i}").into());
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
    let cat_id = col.schema().get_by_name("cat").unwrap().id;
    assert!(col.storage().get_column_dict(0, cat_id, 0).unwrap().is_none());

    col.set_columns(1, {
        let mut a = Attributes::new();
        a.insert("cat".into(), "first-cat".into());
        a
    })
    .unwrap();
    col.verify_invariants().unwrap();
    let dict = col
        .storage()
        .get_column_dict(0, cat_id, 0)
        .unwrap()
        .expect("first string in empty chunk creates a dictionary");
    assert_eq!(dict.find_eq(b"first-cat"), Some(0));
    {
        let block = col
            .storage()
            .get_column_block_pinned(0, cat_id, 0)
            .unwrap()
            .expect("dictionary block");
        let view = izzydb_storage::column::ColumnBlockView::parse(&block).unwrap();
        assert!(view.is_dict());
        assert_eq!(
            view.decode_attr_value_with_dict(0, Some(&dict)).unwrap(),
            AttributeValue::String("first-cat".into())
        );
    }
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::Eq("cat".into(), "first-cat".into()))
            .unwrap(),
        vec![1]
    );

    col.set_columns(2, {
        let mut a = Attributes::new();
        a.insert("cat".into(), "second-cat".into());
        a
    })
    .unwrap();
    col.verify_invariants().unwrap();
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::Eq("cat".into(), "second-cat".into()))
            .unwrap(),
        vec![2]
    );
}

fn term_facet_counts(
    col: &Collection,
    filter: Option<&Filter>,
    attr: &str,
) -> HashMap<String, u64> {
    let got = col
        .facet(filter, &[FacetSpec::terms(attr).with_limit(10_000).with_missing()])
        .unwrap();
    got.terms(attr)
        .unwrap()
        .buckets
        .iter()
        .map(|b| match &b.value {
            ScalarValue::String(s) => (s.clone(), b.count),
            other => panic!("unexpected facet bucket value {other:?}"),
        })
        .collect()
}

#[test]
fn mixed_dict_and_raw_blocks_query_parity() {
    let dir = TempDir::new().unwrap();
    let cfg = CollectionConfig::without_vectors()
        .with_segment_config(SegmentConfig {
            seal_rows: 512,
            defer_column_build: false,
        })
        .with_attribute_config(
            AttributeConfig::new("mix", AttributeType::String)
                .filterable(true)
                .with_dictionary(true),
        )
        .with_attribute("bucket", AttributeType::Int, true);
    let mut col = Collection::open(dir.path(), cfg).unwrap();
    let values = ["a0", "a1", "b0", "b1", "c0", "c1"];
    let mut docs = Vec::new();
    let mut oracle: BTreeMap<DocId, Document> = BTreeMap::new();
    for i in 0..512u64 {
        let mut attrs = Attributes::new();
        if i % 23 != 0 {
            attrs.insert(
                "mix".into(),
                values[(i as usize) % values.len()].into(),
            );
        }
        attrs.insert("bucket".into(), ((i % 8) as i64).into());
        let doc = Document {
            id: i + 1,
            embedding: None,
            attributes: attrs,
        };
        docs.push(doc.clone());
        oracle.insert(doc.id, doc);
    }
    col.upsert_batch(&docs).unwrap();
    col.seal().unwrap();

    // Overflow block 1 in the chunk with > 2 MiB of distinct in-place dictionary appends:
    // block 1 materializes raw while sibling block 0 stays dictionary-coded. Each value stays
    // below the u16 zone-map bound so the filterable column remains queryable.
    let updates: Vec<(DocId, Attributes)> = (257..=512u64)
        .map(|id| {
            let mut a = Attributes::new();
            let value = format!("raw-{id:04}-{}", "z".repeat(9000));
            a.insert("mix".into(), value.into());
            (id, a)
        })
        .collect();
    col.set_columns_batch(&updates).unwrap();
    for (id, attrs) in &updates {
        let value = attrs.get("mix").cloned().unwrap();
        oracle
            .get_mut(id)
            .unwrap()
            .attributes
            .insert("mix".into(), value);
    }
    col.verify_invariants().unwrap();
    let mix_id = col.schema().get_by_name("mix").unwrap().id;
    let block0 = col
        .storage()
        .get_column_block_pinned(0, mix_id, 0)
        .unwrap()
        .expect("block 0");
    let block0_view = izzydb_storage::column::ColumnBlockView::parse(&block0).unwrap();
    assert!(block0_view.is_dict(), "block 0 stays dictionary-coded");
    let block1 = col
        .storage()
        .get_column_block_pinned(0, mix_id, 1)
        .unwrap()
        .expect("block 1");
    let block1_view = izzydb_storage::column::ColumnBlockView::parse(&block1).unwrap();
    assert!(!block1_view.is_dict(), "block 1 materializes raw");

    let filters = vec![
        Filter::Eq("mix".into(), "a0".into()),
        Filter::NotEq("mix".into(), "a0".into()),
        Filter::In("mix".into(), vec!["a0".into(), "b1".into()]),
        Filter::NotIn("mix".into(), vec!["a0".into(), "b1".into()]),
        Filter::Gt("mix".into(), "b0".into()),
        Filter::Lte("mix".into(), "b0".into()),
        Filter::And(vec![
            Filter::Gte("mix".into(), "a".into()),
            Filter::Lt("bucket".into(), 4i64.into()),
        ]),
        Filter::IsNull("mix".into()),
    ];
    for filter in &filters {
        assert_eq!(
            col.resolve_filter_doc_ids(filter).unwrap(),
            oracle_ids(&oracle, filter),
            "mixed filter {filter:?}"
        );
    }

    let selective = Filter::Eq("bucket".into(), 3i64.into());
    for filter in [None, Some(&selective)] {
        let got = term_facet_counts(&col, filter, "mix");
        let mut expected: HashMap<String, u64> = HashMap::new();
        for d in oracle.values() {
            if filter.is_some_and(|f| !eval_oracle(d, f)) {
                continue;
            }
            if let Some(AttributeValue::String(s)) = d.attributes.get("mix") {
                *expected.entry(s.clone()).or_default() += 1;
            }
        }
        assert_eq!(got, expected, "mixed facet filter {filter:?}");
    }

    for spec in [OrderBySpec::asc("mix"), OrderBySpec::desc("mix")] {
        let got = col
            .order_by(std::slice::from_ref(&spec), Some(&selective), 512)
            .unwrap();
        let mut expected: Vec<(DocId, Option<String>)> = oracle
            .iter()
            .filter(|(_, d)| eval_oracle(d, &selective))
            .map(|(&id, d)| {
                let v = match d.attributes.get("mix") {
                    Some(AttributeValue::String(s)) => Some(s.clone()),
                    _ => None,
                };
                (id, v)
            })
            .collect();
        let desc = matches!(spec.direction, izzydb::SortDirection::Desc);
        expected.sort_by(|a, b| {
            let ord = match (&a.1, &b.1) {
                (Some(x), Some(y)) => {
                    if desc {
                        y.cmp(x)
                    } else {
                        x.cmp(y)
                    }
                }
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => std::cmp::Ordering::Equal,
            };
            ord.then_with(|| a.0.cmp(&b.0))
        });
        let got_ids: Vec<DocId> = got.iter().map(|r| r.id).collect();
        let want_ids: Vec<DocId> = expected.into_iter().map(|(id, _)| id).collect();
        assert_eq!(got_ids, want_ids, "mixed order_by {spec:?}");
    }

    // Single dictionary/raw string key aggregation.
    let spec = GroupAggregateSpec::new(
        vec!["mix".into()],
        vec![
            AggregateSpec::min("mix"),
            AggregateSpec::max("mix"),
            AggregateSpec::count_present("mix"),
            AggregateSpec::count(),
        ],
    )
    .with_null_policy(izzydb::GroupNullPolicy::Exclude);
    let got = col.group_by(None, &spec).unwrap();
    let mut expected: HashMap<String, (String,String, u64)> = HashMap::new();
    for d in oracle.values() {
        if let Some(AttributeValue::String(s)) = d.attributes.get("mix") {
            expected
                .entry(s.clone())
                .and_modify(|(mn, mx, count)| {
                    if s < mn {
                        *mn = s.clone();
                    }
                    if s > mx {
                        *mx = s.clone();
                    }
                    *count += 1;
                })
                .or_insert((s.clone(), s.clone(), 1));
        }
    }
    let mut actual = HashMap::new();
    for g in &got.groups {
        let ScalarValue::String(k) = &g.key[0] else {
            panic!("unexpected key {:?}", g.key);
        };
        let str_val = |alias: &str| match g.aggregates.get(alias) {
            Some(izzydb::AggregateValue::Min(Some(ScalarValue::String(s))))
            | Some(izzydb::AggregateValue::Max(Some(ScalarValue::String(s)))) => s.clone(),
            other => panic!("unexpected aggregate {alias}: {other:?}"),
        };
        actual.insert(
            k.clone(),
            (
                str_val("min(mix)"),
                str_val("max(mix)"),
                match g.aggregates.get("count") {
                    Some(izzydb::AggregateValue::Count(c)) => *c,
                    other => panic!("unexpected aggregate {other:?}"),
                },
            ),
        );
    }
    assert_eq!(actual, expected, "mixed group_by mix mismatch");

    // Dictionary-code max over a non-dictionary (Int) group key with a mixed raw/dict payload.
    let spec = GroupAggregateSpec::new(
        vec!["bucket".into()],
        vec![AggregateSpec::max("mix"), AggregateSpec::count()],
    );
    let got = col.group_by(None, &spec).unwrap();
    let mut expected_max: HashMap<i64, (Option<String>, u64)> = HashMap::new();
    for d in oracle.values() {
        let bucket = match d.attributes.get("bucket") {
            Some(AttributeValue::Int(v)) => *v,
            _ => continue,
        };
        let entry = expected_max.entry(bucket).or_insert((None, 0));
        entry.1 += 1;
        if let Some(AttributeValue::String(s)) = d.attributes.get("mix")
            && entry.0.as_ref().is_none_or(|m| s > m)
        {
            entry.0 = Some(s.clone());
        }
    }
    for g in &got.groups {
        let ScalarValue::Int(bucket) = &g.key[0] else {
            panic!("unexpected key {:?}", g.key);
        };
        let max = match g.aggregates.get("max(mix)") {
            Some(izzydb::AggregateValue::Max(Some(ScalarValue::String(s)))) => Some(s.clone()),
            Some(izzydb::AggregateValue::Max(None)) => None,
            other => panic!("unexpected aggregate {other:?}"),
        };
        let count = match g.aggregates.get("count") {
            Some(izzydb::AggregateValue::Count(c)) => *c,
            other => panic!("unexpected aggregate {other:?}"),
        };
        assert_eq!(
            (max, count),
            expected_max[bucket].clone(),
            "mixed group_by bucket bucket={bucket}"
        );
    }
}

#[test]
fn width_zero_constant_blocks_query_parity() {
    let dir = TempDir::new().unwrap();
    let cfg = vectorless_config(512, false);
    let mut col = Collection::open(dir.path(), cfg).unwrap();
    let mut docs = Vec::new();
    let mut oracle: BTreeMap<DocId, Document> = BTreeMap::new();
    for i in 1..=512u64 {
        let mut doc = make_doc(i, None);
        if i <= 256 {
            if i % 8 == 0 {
                doc.attributes.remove("cat");
            } else {
                doc.attributes.insert("cat".into(), "same".into());
            }
        } else {
            doc.attributes.insert("cat".into(), "other".into());
        }
        oracle.insert(doc.id, doc.clone());
        docs.push(doc);
    }
    col.upsert_batch(&docs).unwrap();
    col.seal().unwrap();
    col.verify_invariants().unwrap();

    let cat_id = col.schema().get_by_name("cat").unwrap().id;
    let block0 = col
        .storage()
        .get_column_block_pinned(0, cat_id, 0)
        .unwrap()
        .expect("block 0");
    let view0 = izzydb_storage::column::ColumnBlockView::parse(&block0).unwrap();
    assert_eq!(view0.width, 0);
    assert!(view0.is_dict());
    assert!(view0.present_count > 0 && view0.present_count < 256);
    let block1 = col
        .storage()
        .get_column_block_pinned(0, cat_id, 1)
        .unwrap()
        .expect("block 1");
    let view1 = izzydb_storage::column::ColumnBlockView::parse(&block1).unwrap();
    assert_eq!(view1.width, 0);
    assert!(view1.is_dict());
    assert_eq!(view1.present_count, 256);

    assert_queries_match_oracle(&col, &oracle, "width-zero constant blocks");
}

#[test]
fn sealed_dict_and_open_segment_query_parity() {
    let dir = TempDir::new().unwrap();
    let cfg = vectorless_config(64, false);
    let mut col = Collection::open(dir.path(), cfg).unwrap();
    let mut oracle: BTreeMap<DocId, Document> = BTreeMap::new();
    let first: Vec<Document> = (1..=64).map(|i| make_doc(i, None)).collect();
    for doc in &first {
        oracle.insert(doc.id, doc.clone());
    }
    col.upsert_batch(&first).unwrap();
    col.seal().unwrap();
    col.verify_invariants().unwrap();

    let second: Vec<Document> = (65..=92).map(|i| make_doc(i, None)).collect();
    for doc in &second {
        oracle.insert(doc.id, doc.clone());
    }
    col.upsert_batch(&second).unwrap();
    col.verify_invariants().unwrap();
    let snap = col.segment_snapshot();
    assert!(
        snap.segments
            .values()
            .any(|e| e.meta.state == SegmentState::Sealed),
        "expected a sealed segment"
    );
    assert!(
        snap.segments
            .values()
            .any(|e| e.meta.state != SegmentState::Sealed),
        "expected an open segment"
    );

    assert_queries_match_oracle(&col, &oracle, "sealed dict + open segment");
}
