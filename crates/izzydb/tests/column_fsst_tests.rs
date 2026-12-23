//! FSST-compressed `cf_columns` String columns: seal/deferred/compaction parity, in-place
//! mutations through immutable chunk tables, adaptive raw fallback, dictionary composition,
//! query pushdown (compressed-byte equality, scratch-decoded ranges, GROUP BY, facets), and
//! invariant verification.

use std::collections::{BTreeMap, HashMap};

use izzydb::codec::{
    COLUMN_FSST_KEY_BIT, column_dict_key, column_fsst_key, column_key, is_column_dict_key,
    is_column_fsst_key,
};
use izzydb::facet::FacetSpec;
use izzydb::{
    AggregateSpec, AttributeConfig, AttributeType, AttributeValue, Attributes, Collection,
    CollectionConfig, ColumnWriteMode, DistanceMetric, DocId, Document, Filter, GroupAggregateSpec,
    MaintenanceOptions, OrderBySpec, ScalarValue, SearchOptions, SegmentConfig, TreeConfig,
};
use tempfile::TempDir;

fn fsst_url(i: u64) -> String {
    format!(
        "https://example.com/users/{}/documents/report-final-{}.pdf",
        i % 97,
        i % 13
    )
}

fn fsst_note(i: u64) -> String {
    format!("note/{}/shared-prefix-text-{}.txt", i % 53, i % 7)
}

fn vectorless_config(seal_rows: u32, defer_column_build: bool) -> CollectionConfig {
    CollectionConfig::without_vectors()
        .with_segment_config(SegmentConfig {
            seal_rows,
            defer_column_build,
        })
        .with_attribute_config(
            AttributeConfig::new("url", AttributeType::String)
                .filterable(true)
                .with_fsst(true),
        )
        .with_attribute_config(
            AttributeConfig::new("note", AttributeType::String)
                .filterable(false)
                .with_fsst(true),
        )
        .with_attribute_config(
            AttributeConfig::new("both", AttributeType::String)
                .filterable(true)
                .with_dictionary(true)
                .with_fsst(true),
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
            AttributeConfig::new("url", AttributeType::String)
                .filterable(true)
                .with_fsst(true),
        )
        .with_attribute("score", AttributeType::Float, true)
}

fn make_doc(i: u64) -> Document {
    let mut attrs = Attributes::new();
    if !i.is_multiple_of(7) {
        attrs.insert("url".into(), fsst_url(i).into());
    }
    if !i.is_multiple_of(5) {
        attrs.insert("note".into(), fsst_note(i).into());
    }
    attrs.insert("both".into(), format!("both-{}", i % 4).into());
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
        Filter::NotIn(a, vals) => !vals
            .iter()
            .any(|v| eval_oracle(doc, &Filter::Eq(a.clone(), v.clone()))),
        Filter::In(a, vals) => vals
            .iter()
            .any(|v| eval_oracle(doc, &Filter::Eq(a.clone(), v.clone()))),
        Filter::Lt(a, v) => cmp_oracle(doc, a, v).is_some_and(|o| o == std::cmp::Ordering::Less),
        Filter::Lte(a, v) => {
            cmp_oracle(doc, a, v).is_some_and(|o| o != std::cmp::Ordering::Greater)
        }
        Filter::Gt(a, v) => cmp_oracle(doc, a, v).is_some_and(|o| o == std::cmp::Ordering::Greater),
        Filter::Gte(a, v) => cmp_oracle(doc, a, v).is_some_and(|o| o != std::cmp::Ordering::Less),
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

fn string_attr(doc: &Document, attr: &str) -> Option<String> {
    match doc.attributes.get(attr) {
        Some(AttributeValue::String(s)) => Some(s.clone()),
        _ => None,
    }
}

fn assert_queries_match_oracle(
    col: &Collection,
    oracle: &BTreeMap<DocId, Document>,
    context: &str,
) {
    let url_a = fsst_url(3);
    let url_b = fsst_url(10);
    let filters = vec![
        Filter::Eq("url".into(), url_a.clone().into()),
        Filter::Eq(
            "url".into(),
            "https://never-seen.example.com/x/a/b/c".into(),
        ),
        Filter::NotEq("url".into(), url_a.clone().into()),
        Filter::In(
            "url".into(),
            vec![url_a.clone().into(), url_b.clone().into()],
        ),
        Filter::NotIn("url".into(), vec![url_a.clone().into(), url_b.into()]),
        Filter::Gt(
            "url".into(),
            "https://example.com/users/5/documents/report-final-3.pdf".into(),
        ),
        Filter::Gte(
            "url".into(),
            "https://example.com/users/5/documents/report-final-3.pdf".into(),
        ),
        Filter::Lt(
            "url".into(),
            "https://example.com/users/5/documents/report-final-3.pdf".into(),
        ),
        Filter::Lte(
            "url".into(),
            "https://example.com/users/5/documents/report-final-3.pdf".into(),
        ),
        Filter::IsNull("url".into()),
        Filter::IsNotNull("url".into()),
        Filter::Eq("raw".into(), "raw-2".into()),
        Filter::And(vec![
            Filter::Gt("url".into(), "https://example.com/users/1/".into()),
            Filter::Gte("score".into(), 2.5f64.into()),
        ]),
        Filter::Or(vec![
            Filter::Eq("url".into(), url_a.into()),
            Filter::IsNull("url".into()),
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

    // Term facets on FSST and raw string attributes.
    for attr in ["url", "raw"] {
        let got = col
            .facet(None, &[FacetSpec::terms(attr).with_limit(100_000)])
            .unwrap();
        let mut expected: HashMap<String, u64> = HashMap::new();
        for d in oracle.values() {
            if let Some(s) = string_attr(d, attr) {
                *expected.entry(s).or_default() += 1;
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

    // ORDER BY the FSST column, asc and desc.
    for spec in [OrderBySpec::asc("url"), OrderBySpec::desc("url")] {
        let got = col
            .order_by(std::slice::from_ref(&spec), None, oracle.len().max(1))
            .unwrap();
        let mut expected: Vec<(DocId, Option<String>)> = oracle
            .iter()
            .map(|(&id, d)| (id, string_attr(d, "url")))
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

    // GROUP BY the FSST column (chunk-local compressed grouping).
    let spec = GroupAggregateSpec::new(
        vec!["url".into()],
        vec![AggregateSpec::count(), AggregateSpec::count_present("url")],
    )
    .with_null_policy(izzydb::GroupNullPolicy::Exclude);
    let got = col.group_by(None, &spec).unwrap();
    let mut expected_groups: HashMap<String, u64> = HashMap::new();
    for d in oracle.values() {
        if let Some(s) = string_attr(d, "url") {
            *expected_groups.entry(s).or_default() += 1;
        }
    }
    let mut got_groups = HashMap::new();
    for g in &got.groups {
        let ScalarValue::String(k) = &g.key[0] else {
            panic!("unexpected group key {:?}", g.key);
        };
        let count = match g.aggregates.get("count(url)") {
            Some(izzydb::AggregateValue::Count(c)) => *c,
            other => panic!("unexpected aggregate {other:?}"),
        };
        got_groups.insert(k.clone(), count);
    }
    assert_eq!(got_groups, expected_groups, "{context}: group_by mismatch");

    // GROUP BY raw with MIN/MAX over the FSST column (scratch-decoded extrema).
    let spec = GroupAggregateSpec::new(
        vec!["raw".into()],
        vec![
            AggregateSpec::min("url"),
            AggregateSpec::max("url"),
            AggregateSpec::count(),
        ],
    )
    .with_null_policy(izzydb::GroupNullPolicy::Exclude);
    let got = col.group_by(None, &spec).unwrap();
    let mut expected: HashMap<String, (Option<String>, Option<String>, u64)> = HashMap::new();
    for d in oracle.values() {
        let Some(raw) = string_attr(d, "raw") else {
            continue;
        };
        let url = string_attr(d, "url");
        let entry = expected.entry(raw).or_insert((url.clone(), url.clone(), 0));
        if let Some(u) = &url {
            if entry.0.as_ref().is_none_or(|mn| u < mn) {
                entry.0 = url.clone();
            }
            if entry.1.as_ref().is_none_or(|mx| u > mx) {
                entry.1 = url.clone();
            }
        }
        entry.2 += 1;
    }
    let mut actual: HashMap<String, (Option<String>, Option<String>, u64)> = HashMap::new();
    for g in &got.groups {
        let ScalarValue::String(k) = &g.key[0] else {
            panic!("unexpected group key {:?}", g.key);
        };
        let get_opt = |alias: &str| match g.aggregates.get(alias) {
            Some(izzydb::AggregateValue::Min(Some(ScalarValue::String(s))))
            | Some(izzydb::AggregateValue::Max(Some(ScalarValue::String(s)))) => Some(s.clone()),
            Some(izzydb::AggregateValue::Min(None)) | Some(izzydb::AggregateValue::Max(None)) => {
                None
            }
            other => panic!("unexpected aggregate {alias}: {other:?}"),
        };
        let count = match g.aggregates.get("count") {
            Some(izzydb::AggregateValue::Count(c)) => *c,
            other => panic!("unexpected aggregate {other:?}"),
        };
        actual.insert(k.clone(), (get_opt("min(url)"), get_opt("max(url)"), count));
    }
    assert_eq!(
        actual, expected,
        "{context}: group_by MIN/MAX(url) mismatch"
    );
}

fn attr_id(col: &Collection, name: &str) -> u16 {
    col.schema().get_by_name(name).unwrap().id
}

fn assert_fsst_columns(col: &Collection, name: &str) {
    let target = attr_id(col, name);
    let mut fsst_keys = 0usize;
    let mut data_blocks = 0usize;
    let mut all_fsst = true;
    col.storage()
        .visit_cf_raw("cf_columns", |k, v| {
            let aid = u16::from_be_bytes([k[4], k[5]]);
            if aid != target {
                return Ok(());
            }
            if is_column_fsst_key(k) {
                fsst_keys += 1;
            } else if !is_column_dict_key(k) {
                data_blocks += 1;
                let view = izzydb_storage::column::ColumnBlockView::parse(v)?;
                if !view.is_fsst() {
                    all_fsst = false;
                }
            }
            Ok(())
        })
        .unwrap();
    assert!(fsst_keys > 0, "expected FSST table keys for {name}");
    assert!(data_blocks > 0, "expected data blocks for {name}");
    assert!(all_fsst, "expected {name} blocks to be FSST-coded");
}

fn count_keys(col: &Collection, pred: impl Fn(&[u8]) -> bool) -> usize {
    let mut n = 0usize;
    col.storage()
        .visit_cf_raw("cf_columns", |k, _| {
            if pred(k) {
                n += 1;
            }
            Ok(())
        })
        .unwrap();
    n
}

#[test]
fn seal_deferred_and_reopen_parity() {
    let docs: Vec<Document> = (1..=512).map(make_doc).collect();
    let oracle: BTreeMap<DocId, Document> = docs.iter().map(|d| (d.id, d.clone())).collect();

    let dir = TempDir::new().unwrap();
    let cfg = vectorless_config(256, false);
    let mut col = Collection::open(dir.path(), cfg.clone()).unwrap();
    col.upsert_batch(&docs).unwrap();
    col.seal().unwrap();
    col.verify_invariants().unwrap();
    assert_fsst_columns(&col, "url");
    assert_fsst_columns(&col, "note");
    assert_queries_match_oracle(&col, &oracle, "sealed");
    // The composed attribute used its dictionary (low cardinality).
    let both_id = attr_id(&col, "both");
    assert!(
        count_keys(&col, |k| {
            is_column_dict_key(k) && u16::from_be_bytes([k[4], k[5]]) == both_id
        }) > 0,
        "both column should be dictionary-coded"
    );
    assert_eq!(
        count_keys(&col, |k| {
            is_column_fsst_key(k) && u16::from_be_bytes([k[4], k[5]]) == both_id
        }),
        0,
        "both column should not need FSST tables"
    );

    drop(col);
    let col = Collection::open(dir.path(), cfg).unwrap();
    col.verify_invariants().unwrap();
    assert_fsst_columns(&col, "url");
    assert_queries_match_oracle(&col, &oracle, "reopened");

    // Deferred column build builds FSST blocks during maintenance().
    let dir2 = TempDir::new().unwrap();
    let cfg2 = vectorless_config(256, true);
    let mut col2 = Collection::open(dir2.path(), cfg2).unwrap();
    col2.upsert_batch(&docs).unwrap();
    col2.seal().unwrap();
    assert_eq!(
        count_keys(&col2, is_column_fsst_key),
        0,
        "no FSST tables before maintenance"
    );
    col2.maintenance(MaintenanceOptions::default()).unwrap();
    col2.verify_invariants().unwrap();
    assert_fsst_columns(&col2, "url");
    assert_queries_match_oracle(&col2, &oracle, "deferred maintenance");
}

#[test]
fn inplace_mutations_and_publish() {
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(dir.path(), vectorless_config(256, false)).unwrap();
    let docs: Vec<Document> = (1..=512).map(make_doc).collect();
    let mut oracle: BTreeMap<DocId, Document> = docs.iter().map(|d| (d.id, d.clone())).collect();
    col.upsert_batch(&docs).unwrap();
    col.seal().unwrap();
    col.verify_invariants().unwrap();
    assert_fsst_columns(&col, "url");

    // Unseen string exercising FSST escape bytes (multi-byte UTF-8 + novel symbols).
    let unseen = "ωμέγα-🚀-https://unseen.example.org/never-trained/xyzzy?q=ω";
    col.set_columns(3, {
        let mut a = Attributes::new();
        a.insert("url".into(), unseen.into());
        a
    })
    .unwrap();
    oracle
        .get_mut(&3)
        .unwrap()
        .attributes
        .insert("url".into(), unseen.into());
    col.verify_invariants().unwrap();
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::Eq("url".into(), unseen.into()))
            .unwrap(),
        vec![3]
    );

    // patch + update_by_filter + same-vector upsert all maintain FSST blocks.
    col.patch(
        5,
        izzydb::DocumentPatch::new().with_attribute(
            "url",
            AttributeValue::String("https://patched.example.com/a/b/c".into()),
        ),
    )
    .unwrap();
    oracle
        .get_mut(&5)
        .unwrap()
        .attributes
        .insert("url".into(), "https://patched.example.com/a/b/c".into());
    let f = Filter::Eq("url".into(), fsst_url(10).into());
    col.update_by_filter(
        &f,
        &izzydb::DocumentPatch::new().with_attribute(
            "url",
            AttributeValue::String("https://updated.example.com/x/y/z".into()),
        ),
    )
    .unwrap();
    for d in oracle.values_mut() {
        if eval_oracle(d, &f) {
            d.attributes
                .insert("url".into(), "https://updated.example.com/x/y/z".into());
        }
    }
    let mut updated = oracle.get(&9).cloned().unwrap();
    updated
        .attributes
        .insert("url".into(), "https://upserted.example.com/p/q/r".into());
    col.upsert(9, None, updated.attributes.clone()).unwrap();
    *oracle.get_mut(&9).unwrap() = updated;
    col.verify_invariants().unwrap();
    assert_fsst_columns(&col, "url");
    assert_queries_match_oracle(&col, &oracle, "after inplace paths");

    // Clearing every slot of block 0 yields a valid empty FSST block.
    let url_id = attr_id(&col, "url");
    let mut clears: Vec<(DocId, Attributes)> = Vec::new();
    for id in 1..=256u64 {
        if oracle.contains_key(&id) {
            let mut a = Attributes::new();
            a.insert("url".into(), AttributeValue::Null);
            clears.push((id, a));
        }
    }
    col.set_columns_batch(&clears).unwrap();
    for (id, _) in &clears {
        oracle.get_mut(id).unwrap().attributes.remove("url");
    }
    col.verify_invariants().unwrap();
    {
        let block0 = col
            .storage()
            .get_column_block_pinned(0, url_id, 0)
            .unwrap()
            .expect("block 0 remains keyed");
        let view = izzydb_storage::column::ColumnBlockView::parse(&block0).unwrap();
        assert!(view.is_fsst());
        assert_eq!(view.present_count, 0);
    }
    assert_queries_match_oracle(&col, &oracle, "after clearing block");

    // Whole-column publish (Merge) on the non-filterable FSST column.
    let pairs: Vec<(DocId, AttributeValue)> = (1..=512)
        .filter(|i| i % 3 == 0)
        .map(|i| {
            (
                i,
                AttributeValue::String(format!("published/note/{}/shared-{}.txt", i % 41, i % 5)),
            )
        })
        .collect();
    let pairs_map: HashMap<DocId, AttributeValue> = pairs.iter().cloned().collect();
    let job = col
        .column_ingest()
        .column("note")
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
            .insert("note".into(), val.clone());
    }
    col.verify_invariants().unwrap();
    assert_queries_match_oracle(&col, &oracle, "after publish merge");

    // Replace publish on url: omitted rows become Null.
    let pairs2: Vec<(DocId, AttributeValue)> = (300..=340u64)
        .map(|i| {
            (
                i,
                AttributeValue::String(format!(
                    "https://replaced.example.com/docs/{}/final-report.pdf",
                    i % 29
                )),
            )
        })
        .collect();
    let pairs2_map: HashMap<DocId, AttributeValue> = pairs2.iter().cloned().collect();
    let job = col
        .column_ingest()
        .column("url")
        .mode(ColumnWriteMode::Replace)
        .from_pairs(pairs2)
        .build()
        .unwrap();
    col.publish_columns(job).unwrap();
    for d in oracle.values_mut() {
        match pairs2_map.get(&d.id) {
            Some(v) => {
                d.attributes.insert("url".into(), v.clone());
            }
            None => {
                d.attributes.remove("url");
            }
        }
    }
    col.verify_invariants().unwrap();
    assert_queries_match_oracle(&col, &oracle, "after publish replace");

    drop(col);
    let col = Collection::open(dir.path(), vectorless_config(256, false)).unwrap();
    col.verify_invariants().unwrap();
    assert_queries_match_oracle(&col, &oracle, "after reopen");
}

#[test]
fn tiny_and_incompressible_chunks_fall_back_raw() {
    // Tiny chunk: below the minimum raw-bytes threshold -> raw blocks, no table.
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(dir.path(), vectorless_config(64, false)).unwrap();
    let mut oracle: BTreeMap<DocId, Document> = BTreeMap::new();
    let mut attrs0 = Attributes::new();
    attrs0.insert("url".into(), "tiny".into());
    let mut docs = vec![Document {
        id: 1,
        embedding: None,
        attributes: attrs0,
    }];
    for i in 2..=10u64 {
        let mut a = Attributes::new();
        a.insert("url".into(), format!("u{i}").into());
        a.insert("raw".into(), format!("raw-{}", i % 3).into());
        docs.push(Document {
            id: i,
            embedding: None,
            attributes: a,
        });
    }
    for d in &docs {
        oracle.insert(d.id, d.clone());
    }
    col.upsert_batch(&docs).unwrap();
    col.seal().unwrap();
    col.verify_invariants().unwrap();
    let url_id = attr_id(&col, "url");
    assert_eq!(
        count_keys(&col, |k| {
            is_column_fsst_key(k) && u16::from_be_bytes([k[4], k[5]]) == url_id
        }),
        0,
        "tiny chunk must not emit an FSST table"
    );
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::Eq("url".into(), "u7".into()))
            .unwrap(),
        vec![7]
    );
    assert_eq!(
        col.get(3).unwrap().unwrap().attributes.get("url"),
        Some(&AttributeValue::String("u3".into()))
    );
    // Raw blocks still accept in-place updates.
    col.set_columns(4, {
        let mut a = Attributes::new();
        a.insert("url".into(), "raw-updated".into());
        a
    })
    .unwrap();
    col.verify_invariants().unwrap();
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::Eq("url".into(), "raw-updated".into()))
            .unwrap(),
        vec![4]
    );
    let _ = &mut oracle;
}

#[test]
fn dict_plus_fsst_composition() {
    // High-cardinality compressible `both` values: dictionary falls back, FSST wins.
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(dir.path(), vectorless_config(256, false)).unwrap();
    let mut docs: Vec<Document> = Vec::new();
    for i in 1..=600u64 {
        let mut d = make_doc(i);
        d.attributes.insert(
            "both".into(),
            format!(
                "https://example.com/users/{}/documents/report-final-{}.pdf",
                i,
                i % 13
            )
            .into(),
        );
        docs.push(d);
    }
    col.upsert_batch(&docs).unwrap();
    col.seal().unwrap();
    col.verify_invariants().unwrap();
    let both_id = attr_id(&col, "both");
    assert_eq!(
        count_keys(&col, |k| {
            is_column_dict_key(k) && u16::from_be_bytes([k[4], k[5]]) == both_id
        }),
        0,
        "high-cardinality chunk must not emit a dictionary"
    );
    assert_fsst_columns(&col, "both");
    let target = "https://example.com/users/42/documents/report-final-3.pdf";
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::Eq("both".into(), target.into()))
            .unwrap(),
        vec![42]
    );
    assert_eq!(
        col.get(42).unwrap().unwrap().attributes.get("both"),
        Some(&AttributeValue::String(target.into()))
    );
    // In-place update on an FSST block of a dict+fsst attribute stays FSST-coded.
    col.set_columns(42, {
        let mut a = Attributes::new();
        a.insert(
            "both".into(),
            "https://changed.example.org/ωμέγα/unseen".into(),
        );
        a
    })
    .unwrap();
    col.verify_invariants().unwrap();
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::Eq(
            "both".into(),
            "https://changed.example.org/ωμέγα/unseen".into()
        ))
        .unwrap(),
        vec![42]
    );
}

#[test]
fn compaction_reencodes_fsst_and_retires_sources() {
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(dir.path(), vectorless_config(512, false)).unwrap();
    let mut oracle: BTreeMap<DocId, Document> = BTreeMap::new();
    for batch in 0..3u64 {
        let docs: Vec<Document> = (batch * 512 + 1..=(batch + 1) * 512)
            .map(make_doc)
            .collect();
        for d in &docs {
            oracle.insert(d.id, d.clone());
        }
        col.upsert_batch(&docs).unwrap();
        col.seal().unwrap();
    }
    col.verify_invariants().unwrap();
    assert_fsst_columns(&col, "url");

    for id in 1..=512u64 {
        col.delete(id).unwrap();
        oracle.remove(&id);
    }
    let stats = col.compact(Default::default()).unwrap();
    assert!(stats.segments_forwarded >= 1, "expected compaction");
    col.verify_invariants().unwrap();
    assert_fsst_columns(&col, "url");
    assert_queries_match_oracle(&col, &oracle, "after compaction");

    // Dropped segments must not retain FSST tables once physical compaction reclaims
    // them (leading-segment orphan filter, as for dictionary keys). Forwarding
    // segments legitimately retain their keys until vacuum drops them.
    col.storage().compact_range_all().unwrap();
    let dropped = col.storage().dropped_segments_snapshot();
    let stale = count_keys(&col, |k| {
        is_column_fsst_key(k) && {
            let seg = u32::from_be_bytes(k[0..4].try_into().unwrap());
            dropped.contains(seg)
        }
    });
    assert_eq!(stale, 0, "dropped segments keep no FSST tables");
}

#[test]
fn filtered_vector_search_uses_fsst_predicate() {
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(dir.path(), vector_config(100)).unwrap();
    let mut docs: Vec<Document> = Vec::new();
    for i in 1..=300u64 {
        let mut attrs = Attributes::new();
        attrs.insert("url".into(), fsst_url(i).into());
        attrs.insert("score".into(), ((i % 7) as f64).into());
        docs.push(Document {
            id: i,
            embedding: Some(vec![i as f32, 1.0, 0.5, 0.25]),
            attributes: attrs,
        });
    }
    col.upsert_batch(&docs).unwrap();
    col.seal().unwrap();
    col.verify_invariants().unwrap();
    assert_fsst_columns(&col, "url");

    let target = fsst_url(11);
    let expected_count = docs
        .iter()
        .filter(|d| string_attr(d, "url").as_deref() == Some(target.as_str()))
        .count();
    let hits = col
        .search(
            &[1.0, 1.0, 0.5, 0.25],
            SearchOptions::new(100, 16).with_exact_scan_threshold(1000),
            Some(&Filter::Eq("url".into(), target.clone().into())),
        )
        .unwrap();
    assert_eq!(hits.len(), expected_count.min(100));
    for h in &hits {
        let doc = col.get(h.id).unwrap().unwrap();
        assert_eq!(string_attr(&doc, "url").as_deref(), Some(target.as_str()));
    }
}

#[test]
fn fsst_keys_sort_between_data_and_dict_keys() {
    let data = column_key(7, 3, 4095);
    let fsst = column_fsst_key(7, 3, 0);
    let dict = column_dict_key(7, 3, 0);
    assert_eq!(COLUMN_FSST_KEY_BIT, 0x4000_0000);
    assert!(is_column_fsst_key(&fsst));
    assert!(!is_column_fsst_key(&data));
    assert!(!is_column_fsst_key(&dict));
    assert!(data < fsst, "FSST keys sort after all data blocks");
    assert!(fsst < dict, "FSST keys sort before dictionary keys");
    assert_eq!(
        izzydb::codec::decode_column_fsst_key(&column_fsst_key(7, 3, 5)).unwrap(),
        (7, 3, 5)
    );
    assert!(col_fsst_table_cached(&fsst));
}

fn col_fsst_table_cached(key: &[u8; 10]) -> bool {
    // Storage-level cache round-trip is covered by serving reads above; here just
    // confirm the key decodes through the public codec helpers.
    izzydb::codec::decode_column_fsst_key(key).is_ok()
}

fn assert_both_facet_matches_oracle(
    col: &Collection,
    oracle: &BTreeMap<DocId, Document>,
    context: &str,
) {
    let got = col
        .facet(None, &[FacetSpec::terms("both").with_limit(100_000)])
        .unwrap();
    let mut expected: HashMap<String, u64> = HashMap::new();
    for d in oracle.values() {
        if let Some(s) = string_attr(d, "both") {
            *expected.entry(s).or_default() += 1;
        }
    }
    let actual: HashMap<String, u64> = got
        .terms("both")
        .unwrap()
        .buckets
        .iter()
        .map(|b| match &b.value {
            ScalarValue::String(s) => (s.clone(), b.count),
            other => panic!("unexpected facet bucket value {other:?}"),
        })
        .collect();
    assert_eq!(actual, expected, "{context}: facet both mismatch");
}

#[test]
fn dict_fsst_all_null_block_write_stays_fsst() {
    // One segment/chunk: blocks 0 and 2 carry high-cardinality compressible `both`
    // values (dictionary falls back, FSST wins); block 1 is entirely null for
    // `both`, so the chunk has an FSST table but no block key for block 1.
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(dir.path(), vectorless_config(4096, false)).unwrap();
    let mut docs: Vec<Document> = Vec::new();
    for i in 1..=600u64 {
        let mut d = make_doc(i);
        if (257..=512).contains(&i) {
            d.attributes.remove("both");
        } else {
            d.attributes.insert(
                "both".into(),
                format!(
                    "https://example.com/users/{i}/documents/report-final-{}.pdf",
                    i % 13
                )
                .into(),
            );
        }
        docs.push(d);
    }
    let mut oracle: BTreeMap<DocId, Document> =
        docs.iter().map(|d| (d.id, d.clone())).collect();
    col.upsert_batch(&docs).unwrap();
    col.seal().unwrap();
    col.verify_invariants().unwrap();

    let both_id = attr_id(&col, "both");
    assert_eq!(
        count_keys(&col, |k| {
            is_column_dict_key(k) && u16::from_be_bytes([k[4], k[5]]) == both_id
        }),
        0,
        "high-cardinality both chunk must fall back from dictionary to FSST"
    );
    assert_fsst_columns(&col, "both");
    assert!(
        col.storage()
            .get_column_block_pinned(0, both_id, 1)
            .unwrap()
            .is_none(),
        "all-null block 1 must have no column block key before the write"
    );

    // In-place write into the all-null block: must stage an FSST patch, keeping
    // the dict+fsst chunk uniformly FSST-coded instead of creating a raw block.
    let written = "https://written.example.com/all-null-block/ωμέγα";
    col.set_columns(300, {
        let mut a = Attributes::new();
        a.insert("both".into(), written.into());
        a
    })
    .unwrap();
    oracle
        .get_mut(&300)
        .unwrap()
        .attributes
        .insert("both".into(), written.into());
    col.verify_invariants().unwrap();

    let block1 = col
        .storage()
        .get_column_block_pinned(0, both_id, 1)
        .unwrap()
        .expect("block 1 must exist after the write");
    let view = izzydb_storage::column::ColumnBlockView::parse(&block1).unwrap();
    assert!(
        view.is_fsst(),
        "write to an all-null block of an FSST-fallback chunk must stay FSST-coded"
    );
    assert_fsst_columns(&col, "both");
    assert_eq!(
        col.get(300).unwrap().unwrap().attributes.get("both"),
        Some(&AttributeValue::String(written.into()))
    );

    // Oracle parity on the written attribute across filter, facet, group_by, order_by.
    assert_queries_match_oracle(&col, &oracle, "dict+fsst all-null block write");
    assert_both_facet_matches_oracle(&col, &oracle, "dict+fsst all-null block write");
    assert_eq!(
        col.resolve_filter_doc_ids(&Filter::Eq("both".into(), written.into()))
            .unwrap(),
        vec![300]
    );
    let gt = Filter::Gt(
        "both".into(),
        "https://example.com/users/5".into(),
    );
    assert_eq!(
        col.resolve_filter_doc_ids(&gt).unwrap(),
        oracle_ids(&oracle, &gt),
        "range filter on both mismatch"
    );

    let spec = GroupAggregateSpec::new(
        vec!["both".into()],
        vec![AggregateSpec::count()],
    )
    .with_null_policy(izzydb::GroupNullPolicy::Exclude);
    let got = col.group_by(None, &spec).unwrap();
    let mut expected_groups: HashMap<String, u64> = HashMap::new();
    for d in oracle.values() {
        if let Some(s) = string_attr(d, "both") {
            *expected_groups.entry(s).or_default() += 1;
        }
    }
    let mut got_groups = HashMap::new();
    for g in &got.groups {
        let ScalarValue::String(k) = &g.key[0] else {
            panic!("unexpected group key {:?}", g.key);
        };
        let count = match g.aggregates.get("count") {
            Some(izzydb::AggregateValue::Count(c)) => *c,
            other => panic!("unexpected aggregate {other:?}"),
        };
        got_groups.insert(k.clone(), count);
    }
    assert_eq!(got_groups, expected_groups, "group_by both mismatch");

    let got_ids: Vec<DocId> = col
        .order_by(
            std::slice::from_ref(&OrderBySpec::asc("both")),
            None,
            oracle.len().max(1),
        )
        .unwrap()
        .iter()
        .map(|r| r.id)
        .collect();
    let mut expected_order: Vec<(DocId, Option<String>)> = oracle
        .iter()
        .map(|(&id, d)| (id, string_attr(d, "both")))
        .collect();
    expected_order.sort_by(|a, b| {
        let ord = match (&a.1, &b.1) {
            (Some(x), Some(y)) => x.cmp(y),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => std::cmp::Ordering::Equal,
        };
        ord.then_with(|| a.0.cmp(&b.0))
    });
    assert_eq!(
        got_ids,
        expected_order.into_iter().map(|(id, _)| id).collect::<Vec<_>>(),
        "order_by both mismatch"
    );
}

#[test]
fn dict_fsst_fallback_facet_matches_oracle() {
    // Scenario 0: every `both` value distinct. Scenario 1: 301 distinct values,
    // each repeated (600 rows), still below the dictionary reuse bar
    // (`dict_len * 2 > total_present`), so both fall back to FSST. Columnar
    // faceting must count them through the compressed-slice path.
    for scenario in 0..2u32 {
        let dir = TempDir::new().unwrap();
        let mut col = Collection::open(dir.path(), vectorless_config(4096, false)).unwrap();
        let mut docs: Vec<Document> = Vec::new();
        for i in 1..=600u64 {
            let mut d = make_doc(i);
            let both = if scenario == 0 {
                format!(
                    "https://example.com/users/{i}/documents/report-final-{}.pdf",
                    i % 13
                )
            } else {
                let k = i % 301;
                format!(
                    "https://example.com/users/{k}/documents/report-final-{}.pdf",
                    k % 13
                )
            };
            d.attributes.insert("both".into(), both.into());
            docs.push(d);
        }
        let oracle: BTreeMap<DocId, Document> =
            docs.iter().map(|d| (d.id, d.clone())).collect();
        col.upsert_batch(&docs).unwrap();
        col.seal().unwrap();
        col.verify_invariants().unwrap();

        let both_id = attr_id(&col, "both");
        assert_eq!(
            count_keys(&col, |k| {
                is_column_dict_key(k) && u16::from_be_bytes([k[4], k[5]]) == both_id
            }),
            0,
            "scenario {scenario}: both chunk must fall back from dictionary to FSST"
        );
        assert_fsst_columns(&col, "both");
        assert_both_facet_matches_oracle(&col, &oracle, &format!("scenario {scenario}"));
    }
}
