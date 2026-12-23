//! `GroupBy`: standalone grouped aggregation and grouped search, checked against brute-force
//! oracles built from the ungrouped query paths and an in-memory copy of every document.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Debug;

use izzydb::{
    AggregateScope, AggregateSpec, AggregateValue, AttributeType, AttributeValue, Attributes,
    Bm25Result, Collection, CollectionConfig, CompactionOptions, DistanceMetric, DocId,
    DocumentPatch, Filter, FullTextSearchConfig, GroupAggregateSpec, GroupBySpec, GroupNullPolicy,
    GroupSort, GroupedSearchResponse, HybridSearchOptions, NullsOrder, OrderBySpec, OrderedResult,
    QueryOutput, QueryRequest, RankBy, ScalarValue, SearchOptions, TreeConfig, TreeError,
    cmp_aggregate_value, facet_types::cmp_scalar_value,
};
use tempfile::TempDir;

const N: u64 = 2_600;

fn tree() -> TreeConfig {
    TreeConfig {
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
    }
}

fn config(vector: bool) -> CollectionConfig {
    let mut cfg = CollectionConfig::new(tree())
        .with_seal_rows(700)
        .with_attribute("doc", AttributeType::Uint, true)
        .with_attribute("tenant", AttributeType::String, true)
        .with_attribute("cat", AttributeType::Int, true)
        .with_attribute("flag", AttributeType::Bool, true)
        .with_attribute("score", AttributeType::Int, true)
        .with_attribute("price", AttributeType::Float, false)
        .with_attribute("note", AttributeType::String, false)
        .with_attribute("tags", AttributeType::StringArray, true)
        .with_attribute("region", AttributeType::String, true)
        .with_fts_attribute(
            "body",
            AttributeType::String,
            false,
            FullTextSearchConfig::default(),
        );
    if !vector {
        cfg.vector = None;
    }
    cfg
}

fn attrs_for(id: u64) -> Attributes {
    let mut a = Attributes::new();
    // Five chunks per document, so every group has several hits.
    a.insert("doc".into(), AttributeValue::Uint(id / 5));
    if !id.is_multiple_of(11) {
        a.insert(
            "tenant".into(),
            ["acme", "globex", "initech", "umbrella"][(id % 4) as usize].into(),
        );
    }
    a.insert("cat".into(), AttributeValue::Int((id % 7) as i64 - 3));
    a.insert("flag".into(), AttributeValue::Bool(id.is_multiple_of(3)));
    if !id.is_multiple_of(13) {
        a.insert("score".into(), AttributeValue::Int(((id * 7) % 50) as i64));
    }
    if !id.is_multiple_of(9) {
        let price = if id.is_multiple_of(97) {
            -0.0
        } else {
            (id % 40) as f64 / 2.0
        };
        a.insert("price".into(), AttributeValue::Float(price));
    }
    if !id.is_multiple_of(17) {
        a.insert(
            "note".into(),
            ["pear", "apple", "fig", "kiwi", "plum"][(id % 5) as usize].into(),
        );
    }
    a.insert("tags".into(), vec!["x".to_string()].into());
    if !id.is_multiple_of(10) {
        a.insert(
            "region".into(),
            ["eu", "us", "apac"][(id % 3) as usize].into(),
        );
    }
    let words = ["alpha", "beta", "gamma", "delta"];
    a.insert(
        "body".into(),
        format!(
            "{} {} {}",
            words[(id % 4) as usize],
            words[((id / 4) % 4) as usize],
            if id.is_multiple_of(6) {
                "alpha alpha"
            } else {
                "common"
            }
        )
        .into(),
    );
    a
}

fn vector_for(id: u64) -> Vec<f32> {
    let x = (id % 29) as f32;
    let y = (id % 31) as f32;
    vec![x, y, (id % 7) as f32, ((id / 5) % 11) as f32]
}

type Docs = HashMap<DocId, Attributes>;

fn build(dir: &TempDir, vector: bool) -> (Collection, Docs) {
    let mut col = Collection::open(dir.path(), config(vector)).unwrap();
    let mut docs = Docs::new();
    for id in 0..N {
        let a = attrs_for(id);
        col.upsert(id, vector.then(|| vector_for(id)).as_deref(), a.clone())
            .unwrap();
        docs.insert(id, a);
    }
    (col, docs)
}

/// Delete, patch and re-point some documents across sealed and open segments.
fn mutate(col: &mut Collection, docs: &mut Docs, vector: bool) {
    for id in (0..N).step_by(7) {
        if id % 14 == 0 {
            col.delete(id).unwrap();
            docs.remove(&id);
        } else {
            let doc = (id / 5 + 3) % 60;
            col.patch(
                id,
                DocumentPatch::new()
                    .with_attribute("doc", AttributeValue::Uint(doc))
                    .with_attribute("tenant", AttributeValue::Null)
                    .with_attribute("price", AttributeValue::Float(1.5)),
            )
            .unwrap();
            let a = docs.get_mut(&id).unwrap();
            a.insert("doc".into(), AttributeValue::Uint(doc));
            a.remove("tenant");
            a.insert("price".into(), AttributeValue::Float(1.5));
        }
    }
    let _ = vector;
}

// -------------------------------------------------------------------------------------------
// Oracles
// -------------------------------------------------------------------------------------------

fn scalar(v: Option<&AttributeValue>) -> ScalarValue {
    match v {
        Some(AttributeValue::Int(x)) => ScalarValue::Int(*x),
        Some(AttributeValue::Uint(x)) => ScalarValue::Uint(*x),
        Some(AttributeValue::Float(x)) => ScalarValue::Float(if *x == 0.0 { 0.0 } else { *x }),
        Some(AttributeValue::String(x)) => ScalarValue::String(x.clone()),
        Some(AttributeValue::Bool(x)) => ScalarValue::Bool(*x),
        _ => ScalarValue::Null,
    }
}

fn key_of(docs: &Docs, id: DocId, attrs: &[String]) -> Vec<ScalarValue> {
    attrs.iter().map(|a| scalar(docs[&id].get(a))).collect()
}

fn null_keyed(key: &[ScalarValue]) -> bool {
    key.iter().any(|v| matches!(v, ScalarValue::Null))
}

fn num(v: &ScalarValue) -> Option<f64> {
    match v {
        ScalarValue::Int(x) => Some(*x as f64),
        ScalarValue::Uint(x) => Some(*x as f64),
        ScalarValue::Float(x) => Some(*x),
        _ => None,
    }
}

fn oracle_aggregates(
    docs: &Docs,
    members: &[DocId],
    specs: &[AggregateSpec],
) -> BTreeMap<String, AggregateValue> {
    use izzydb::AggregateKind as K;
    specs
        .iter()
        .map(|spec| {
            let values = |attr: &str| -> Vec<ScalarValue> {
                members
                    .iter()
                    .map(|id| scalar(docs[id].get(attr)))
                    .filter(|v| !matches!(v, ScalarValue::Null))
                    .collect()
            };
            let value = match &spec.kind {
                K::Count => AggregateValue::Count(members.len() as u64),
                K::CountPresent(a) => AggregateValue::Count(values(a).len() as u64),
                K::Sum(a) => AggregateValue::Sum(values(a).iter().filter_map(num).sum()),
                K::Avg(a) => {
                    let v: Vec<f64> = values(a).iter().filter_map(num).collect();
                    AggregateValue::Avg(
                        (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64),
                    )
                }
                K::Min(a) => AggregateValue::Min(values(a).into_iter().min_by(cmp_scalar_value)),
                K::Max(a) => AggregateValue::Max(values(a).into_iter().max_by(cmp_scalar_value)),
            };
            (spec.alias.clone(), value)
        })
        .collect()
}

fn all_specs() -> Vec<AggregateSpec> {
    vec![
        AggregateSpec::count(),
        AggregateSpec::count_present("score"),
        AggregateSpec::sum("score"),
        AggregateSpec::avg("price"),
        AggregateSpec::min("price"),
        AggregateSpec::max("score"),
        AggregateSpec::min("note"),
        AggregateSpec::max("note"),
    ]
}

fn population(col: &Collection, docs: &Docs, filter: Option<&Filter>) -> Vec<DocId> {
    let mut ids: Vec<DocId> = match filter {
        None => docs.keys().copied().collect(),
        Some(f) => col.resolve_filter_doc_ids(f).unwrap(),
    };
    ids.sort_unstable();
    ids
}

type KeyGroups = Vec<(Vec<ScalarValue>, Vec<DocId>)>;

/// Brute-force `GROUP BY`: groups in ascending key order.
fn oracle_groups(
    docs: &Docs,
    ids: &[DocId],
    attrs: &[String],
    policy: GroupNullPolicy,
) -> KeyGroups {
    let mut groups: Vec<(Vec<ScalarValue>, Vec<DocId>)> = Vec::new();
    for &id in ids {
        let key = key_of(docs, id, attrs);
        if policy == GroupNullPolicy::Exclude && null_keyed(&key) {
            continue;
        }
        match groups.iter_mut().find(|(k, _)| *k == key) {
            Some((_, members)) => members.push(id),
            None => groups.push((key, vec![id])),
        }
    }
    groups.sort_by(|a, b| {
        a.0.iter()
            .zip(&b.0)
            .map(|(x, y)| cmp_scalar_value(x, y))
            .find(|o| o.is_ne())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    groups
}

fn check_group_by(
    col: &Collection,
    docs: &Docs,
    filter: Option<&Filter>,
    attrs: &[&str],
    spec: GroupAggregateSpec,
) {
    let attrs_s: Vec<String> = attrs.iter().map(|s| s.to_string()).collect();
    let ids = population(col, docs, filter);
    let mut want: Vec<(Vec<ScalarValue>, BTreeMap<String, AggregateValue>, u64)> =
        oracle_groups(docs, &ids, &attrs_s, spec.null_policy)
            .into_iter()
            .filter(|(_, m)| m.len() as u64 >= spec.min_count)
            .map(|(k, m)| {
                let aggs = oracle_aggregates(docs, &m, &spec.aggregates);
                (k, aggs, m.len() as u64)
            })
            .collect();
    let total_groups = want.len() as u64;
    let total_rows = want.iter().map(|g| g.2).sum();
    let cmp_key = |a: &Vec<ScalarValue>, b: &Vec<ScalarValue>| {
        a.iter()
            .zip(b)
            .map(|(x, y)| cmp_scalar_value(x, y))
            .find(|o| o.is_ne())
            .unwrap_or(std::cmp::Ordering::Equal)
    };
    let by_alias = |a: &BTreeMap<String, AggregateValue>,
                    b: &BTreeMap<String, AggregateValue>,
                    alias: &str| { cmp_aggregate_value(&a[alias], &b[alias]) };
    match &spec.sort {
        GroupSort::KeyAsc => want.sort_by(|a, b| cmp_key(&a.0, &b.0)),
        GroupSort::KeyDesc => want.sort_by(|a, b| cmp_key(&b.0, &a.0)),
        GroupSort::AggregateDesc(al) => {
            want.sort_by(|a, b| by_alias(&b.1, &a.1, al).then_with(|| cmp_key(&a.0, &b.0)))
        }
        GroupSort::AggregateAsc(al) => {
            want.sort_by(|a, b| by_alias(&a.1, &b.1, al).then_with(|| cmp_key(&a.0, &b.0)))
        }
    }
    if let Some(limit) = spec.limit {
        want.truncate(limit);
    }
    let got = col.group_by(filter, &spec).unwrap();
    let got_groups: Vec<_> = got
        .groups
        .iter()
        .map(|g| (g.key.clone(), g.aggregates.clone()))
        .collect();
    let want_groups: Vec<_> = want.into_iter().map(|(k, a, _)| (k, a)).collect();
    assert_eq!(
        got_groups, want_groups,
        "attrs={attrs:?} filter={filter:?} spec={spec:?}"
    );
    assert_eq!(got.total_groups, total_groups, "total_groups {spec:?}");
    assert_eq!(got.total_rows, total_rows, "total_rows {spec:?}");
}

fn filters() -> Vec<Option<Filter>> {
    vec![
        None,
        Some(Filter::Eq("tenant".into(), "acme".into())),
        Some(Filter::Gt("score".into(), ScalarValue::Int(20))),
        Some(Filter::And(vec![
            Filter::In(
                "cat".into(),
                vec![ScalarValue::Int(-3), ScalarValue::Int(2)],
            ),
            Filter::Not(Box::new(Filter::Eq("flag".into(), ScalarValue::Bool(true)))),
        ])),
        Some(Filter::Eq("tenant".into(), "nope".into())),
    ]
}

fn check_standalone(col: &Collection, docs: &Docs) {
    let count = || vec![AggregateSpec::count()];
    for filter in filters() {
        let f = filter.as_ref();
        // Counts over one filterable key (global counts / posting intersection / hash).
        for attr in ["tenant", "cat", "flag", "region", "doc"] {
            for policy in [GroupNullPolicy::Group, GroupNullPolicy::Exclude] {
                check_group_by(
                    col,
                    docs,
                    f,
                    &[attr],
                    GroupAggregateSpec::new(vec![attr.into()], count()).with_null_policy(policy),
                );
            }
        }
        // Every aggregate kind over single, non-filterable and composite keys.
        for attrs in [
            vec!["tenant"],
            vec!["note"],
            vec!["cat", "flag"],
            vec!["tenant", "note", "region"],
            vec!["price"],
        ] {
            for policy in [GroupNullPolicy::Group, GroupNullPolicy::Exclude] {
                check_group_by(
                    col,
                    docs,
                    f,
                    &attrs,
                    GroupAggregateSpec::new(
                        attrs.iter().map(|s| s.to_string()).collect(),
                        all_specs(),
                    )
                    .with_null_policy(policy),
                );
            }
        }
        // Counts-only extras that the global-counts path derives from the key itself.
        check_group_by(
            col,
            docs,
            f,
            &["cat"],
            GroupAggregateSpec::new(
                vec!["cat".into()],
                vec![
                    AggregateSpec::count(),
                    AggregateSpec::count_present("cat"),
                    AggregateSpec::min("cat"),
                    AggregateSpec::max("cat"),
                ],
            ),
        );
        // Sorting, limits and min_count.
        for sort in [
            GroupSort::KeyAsc,
            GroupSort::KeyDesc,
            GroupSort::AggregateDesc("count".into()),
            GroupSort::AggregateAsc("count".into()),
        ] {
            for (limit, min_count) in [(None, 1), (Some(3), 1), (Some(2), 30), (None, 100_000)] {
                let mut spec = GroupAggregateSpec::new(vec!["tenant".into()], count())
                    .with_sort(sort.clone())
                    .with_min_count(min_count);
                spec.limit = limit;
                check_group_by(col, docs, f, &["tenant"], spec);
            }
        }
        check_group_by(
            col,
            docs,
            f,
            &["doc"],
            GroupAggregateSpec::new(
                vec!["doc".into()],
                vec![AggregateSpec::count(), AggregateSpec::avg("price")],
            )
            .with_sort(GroupSort::AggregateDesc("avg(price)".into()))
            .with_limit(7),
        );
    }
}

#[test]
fn standalone_group_by_matches_oracle_across_segments_and_mutation() {
    let dir = TempDir::new().unwrap();
    let (mut col, mut docs) = build(&dir, false);
    check_standalone(&col, &docs);
    mutate(&mut col, &mut docs, false);
    check_standalone(&col, &docs);
    col.seal().unwrap();
    col.compact(CompactionOptions::default()).unwrap();
    check_standalone(&col, &docs);
}

#[test]
fn standalone_group_by_strategies() {
    let dir = TempDir::new().unwrap();
    let (col, _) = build(&dir, false);
    let strategy = |filter: Option<&Filter>, spec: &GroupAggregateSpec| {
        let (_, trace) = col
            .run_with_trace(&QueryRequest::GroupAggregate { filter, spec })
            .unwrap();
        trace.stats.group_strategy
    };
    let counts = GroupAggregateSpec::new(vec!["tenant".into()], vec![AggregateSpec::count()]);
    assert_eq!(strategy(None, &counts), Some("global_counts"));

    let broad = Filter::Gt("score".into(), ScalarValue::Int(5));
    assert_eq!(strategy(Some(&broad), &counts), Some("posting_intersect"));
    let narrow = Filter::Eq("tenant".into(), "acme".into());
    let narrow_pop = Filter::And(vec![
        narrow,
        Filter::Lt("score".into(), ScalarValue::Int(3)),
    ]);
    assert_eq!(strategy(Some(&narrow_pop), &counts), Some("hash_aggregate"));

    let avg = GroupAggregateSpec::new(vec!["tenant".into()], vec![AggregateSpec::avg("price")]);
    assert_eq!(strategy(None, &avg), Some("hash_aggregate"));
    let composite = GroupAggregateSpec::new(
        vec!["tenant".into(), "cat".into()],
        vec![AggregateSpec::count()],
    );
    assert_eq!(strategy(None, &composite), Some("hash_aggregate"));
    let unfilterable = GroupAggregateSpec::new(vec!["note".into()], vec![AggregateSpec::count()]);
    assert_eq!(strategy(None, &unfilterable), Some("hash_aggregate"));

    // The plan is inspectable without running.
    let report = col
        .explain(&QueryRequest::GroupAggregate {
            filter: None,
            spec: &counts,
        })
        .unwrap()
        .to_string();
    assert!(report.contains("GroupAggregate [tenant]"), "{report}");
    assert!(report.contains("GroupAgg global_counts"), "{report}");
}

#[test]
fn standalone_group_by_validation() {
    let dir = TempDir::new().unwrap();
    let (col, _) = build(&dir, false);
    let count = || vec![AggregateSpec::count()];
    let bad = [
        GroupAggregateSpec::new(vec![], count()),
        GroupAggregateSpec::new(vec!["nope".into()], count()),
        GroupAggregateSpec::new(vec!["tags".into()], count()),
        GroupAggregateSpec::new(vec!["doc".into(), "doc".into()], count()),
        GroupAggregateSpec::new(vec!["doc".into()], vec![]),
        GroupAggregateSpec::new(vec!["doc".into()], vec![AggregateSpec::sum("note")]),
        GroupAggregateSpec::new(vec!["doc".into()], vec![AggregateSpec::min("flag")]),
        GroupAggregateSpec::new(vec!["doc".into()], count())
            .with_null_policy(GroupNullPolicy::Singleton),
        GroupAggregateSpec::new(vec!["doc".into()], count())
            .with_sort(GroupSort::KeyAsc)
            .with_sort(GroupSort::AggregateAsc("missing".into())),
    ];
    for spec in &bad {
        assert!(
            matches!(col.group_by(None, spec), Err(TreeError::InvalidQuery(_))),
            "{spec:?}"
        );
    }
    let empty = Collection::open(TempDir::new().unwrap().path(), config(false)).unwrap();
    let resp = empty
        .group_by(None, &GroupAggregateSpec::new(vec!["doc".into()], count()))
        .unwrap();
    assert!(resp.groups.is_empty());
    assert_eq!((resp.total_groups, resp.total_rows), (0, 0));
}

#[test]
fn group_by_reads_columns_with_point_overwrites() {
    let dir = TempDir::new().unwrap();
    let (mut col, mut docs) = build(&dir, false);
    let updates: Vec<(DocId, Attributes)> = (0..40u64)
        .map(|id| {
            let mut a = Attributes::new();
            a.insert("region".into(), "mars".into());
            (id * 3, a)
        })
        .collect();
    col.set_columns_batch(&updates).unwrap();
    for (id, a) in &updates {
        docs.get_mut(id)
            .unwrap()
            .insert("region".into(), a["region"].clone());
    }
    for filter in filters() {
        let f = filter.as_ref();
        check_group_by(
            &col,
            &docs,
            f,
            &["region"],
            GroupAggregateSpec::new(vec!["region".into()], all_specs()),
        );
        check_group_by(
            &col,
            &docs,
            f,
            &["region", "cat"],
            GroupAggregateSpec::new(vec!["region".into(), "cat".into()], all_specs()),
        );
    }
}

// -------------------------------------------------------------------------------------------
// Grouped search
// -------------------------------------------------------------------------------------------

/// Collapse a full ungrouped ranking the way a grouped query must.
fn group_ranking<H: Clone>(
    ranking: &[H],
    doc_of: impl Fn(&H) -> DocId,
    docs: &Docs,
    spec: &GroupBySpec,
) -> Vec<(Vec<ScalarValue>, Vec<H>)> {
    let mut groups: Vec<(Vec<ScalarValue>, Vec<H>, bool)> = Vec::new();
    for hit in ranking {
        let key = key_of(docs, doc_of(hit), &spec.attrs);
        let nk = null_keyed(&key);
        if nk && spec.null_policy == GroupNullPolicy::Exclude {
            continue;
        }
        if nk && spec.null_policy == GroupNullPolicy::Singleton {
            groups.push((key, vec![hit.clone()], true));
            continue;
        }
        match groups
            .iter_mut()
            .find(|(k, _, single)| !*single && *k == key)
        {
            Some((_, hits, _)) => {
                if hits.len() < spec.group_size {
                    hits.push(hit.clone());
                }
            }
            None => groups.push((key, vec![hit.clone()], false)),
        }
    }
    groups.truncate(spec.max_groups);
    groups.into_iter().map(|(k, h, _)| (k, h)).collect()
}

fn assert_grouped<H: Clone + PartialEq + Debug>(
    got: &GroupedSearchResponse<H>,
    ranking: &[H],
    doc_of: impl Fn(&H) -> DocId,
    docs: &Docs,
    spec: &GroupBySpec,
    members: &[DocId],
    ctx: &str,
) {
    let want = group_ranking(ranking, &doc_of, docs, spec);
    let got_pairs: Vec<_> = got
        .groups
        .iter()
        .map(|g| (g.key.clone(), g.hits.clone()))
        .collect();
    assert_eq!(got_pairs, want, "{ctx}: spec={spec:?}");
    // Aggregations.
    for g in &got.groups {
        if spec.aggregates.is_empty() {
            assert!(g.aggregates.is_empty(), "{ctx}");
            continue;
        }
        let covered: Vec<DocId> = match spec.aggregate_scope {
            AggregateScope::GroupHits => g.hits.iter().map(&doc_of).collect(),
            AggregateScope::MatchedPopulation => {
                let single = spec.null_policy == GroupNullPolicy::Singleton && null_keyed(&g.key);
                if single {
                    g.hits.iter().map(&doc_of).collect()
                } else {
                    members
                        .iter()
                        .copied()
                        .filter(|id| key_of(docs, *id, &spec.attrs) == g.key)
                        .collect()
                }
            }
        };
        assert_eq!(
            g.aggregates,
            oracle_aggregates(docs, &covered, &spec.aggregates),
            "{ctx}: aggregates of {:?} spec={spec:?}",
            g.key
        );
    }
}

fn group_specs() -> Vec<GroupBySpec> {
    let mut specs = Vec::new();
    for max_groups in [1usize, 3, 12, 400] {
        for group_size in [1usize, 2, 4] {
            specs.push(GroupBySpec::new("doc", max_groups).with_group_size(group_size));
        }
    }
    for attrs in [
        vec!["tenant"],
        vec!["note"],
        vec!["region"],
        vec!["cat", "tenant"],
        vec!["price", "flag"],
    ] {
        for policy in [
            GroupNullPolicy::Group,
            GroupNullPolicy::Exclude,
            GroupNullPolicy::Singleton,
        ] {
            specs.push(
                GroupBySpec::composite(attrs.iter().map(|s| s.to_string()).collect(), 6)
                    .with_group_size(3)
                    .with_null_policy(policy),
            );
        }
    }
    specs
}

fn with_aggregates(spec: GroupBySpec, scope: AggregateScope) -> GroupBySpec {
    spec.with_aggregates(all_specs())
        .with_aggregate_scope(scope)
}

fn check_order_by_grouped(col: &Collection, docs: &Docs) {
    let orders: Vec<Vec<OrderBySpec>> = vec![
        vec![OrderBySpec::asc("score")],
        vec![OrderBySpec::desc("doc"), OrderBySpec::asc("price")],
        vec![
            OrderBySpec::asc("cat").with_nulls(NullsOrder::First),
            OrderBySpec::desc("score"),
        ],
        vec![OrderBySpec::desc("score").with_nulls(NullsOrder::First)],
    ];
    for order_by in &orders {
        for filter in filters() {
            let f = filter.as_ref();
            let ranking: Vec<OrderedResult> = col.query_ordered(order_by, f, N as usize).unwrap();
            let members = population(col, docs, f);
            for spec in group_specs() {
                let got = col.order_by_grouped(order_by, f, &spec).unwrap();
                assert_grouped(
                    &got,
                    &ranking,
                    |h| h.id,
                    docs,
                    &spec,
                    &members,
                    &format!("order_by {order_by:?} filter {f:?}"),
                );
            }
            // Grouping by the primary sort key: each value batch is one whole group.
            for max_groups in [1usize, 4, 400] {
                for group_size in [1usize, 3] {
                    for policy in [
                        GroupNullPolicy::Group,
                        GroupNullPolicy::Exclude,
                        GroupNullPolicy::Singleton,
                    ] {
                        let spec = GroupBySpec::new(order_by[0].attr.clone(), max_groups)
                            .with_group_size(group_size)
                            .with_null_policy(policy);
                        let got = col.order_by_grouped(order_by, f, &spec).unwrap();
                        assert_grouped(
                            &got,
                            &ranking,
                            |h| h.id,
                            docs,
                            &spec,
                            &members,
                            &format!("aligned order_by {order_by:?} filter {f:?}"),
                        );
                    }
                }
            }
            for scope in [AggregateScope::MatchedPopulation, AggregateScope::GroupHits] {
                for base in [
                    GroupBySpec::new("tenant", 3).with_group_size(2),
                    GroupBySpec::new("note", 4),
                    GroupBySpec::composite(vec!["cat".into(), "region".into()], 5)
                        .with_null_policy(GroupNullPolicy::Singleton),
                ] {
                    let spec = with_aggregates(base, scope);
                    let got = col.order_by_grouped(order_by, f, &spec).unwrap();
                    assert_grouped(
                        &got,
                        &ranking,
                        |h| h.id,
                        docs,
                        &spec,
                        &members,
                        &format!("order_by+aggs {order_by:?} filter {f:?}"),
                    );
                }
            }
        }
    }
}

#[test]
fn order_by_grouped_is_exact() {
    let dir = TempDir::new().unwrap();
    let (mut col, mut docs) = build(&dir, false);
    check_order_by_grouped(&col, &docs);
    mutate(&mut col, &mut docs, false);
    check_order_by_grouped(&col, &docs);
}

fn rank_exprs() -> Vec<RankBy> {
    vec![
        // Lexical.
        RankBy::bm25("body", "alpha"),
        RankBy::bm25("body", "common"),
        // Rescored.
        RankBy::product_all(vec![
            RankBy::bm25("body", "alpha"),
            RankBy::saturate("score", 25.0),
        ]),
        // Monotone.
        RankBy::attribute("score"),
        RankBy::saturate("score", 25.0),
        // General.
        RankBy::sum(vec![
            RankBy::bm25("body", "beta"),
            RankBy::filter(Filter::Eq("tenant".into(), "acme".into())),
        ]),
    ]
}

fn check_query_grouped(col: &Collection, docs: &Docs) {
    for rank_by in rank_exprs() {
        for filter in filters() {
            let f = filter.as_ref();
            let ranking: Vec<Bm25Result> = col.query(&rank_by, f, N as usize).unwrap();
            let members: Vec<DocId> = {
                let matched: HashSet<DocId> = ranking.iter().map(|h| h.id).collect();
                population(col, docs, f)
                    .into_iter()
                    .filter(|id| matched.contains(id))
                    .collect()
            };
            for spec in group_specs() {
                let got = col.query_grouped(&rank_by, f, &spec).unwrap();
                assert_grouped(
                    &got,
                    &ranking,
                    |h| h.id,
                    docs,
                    &spec,
                    &members,
                    &format!("rank {rank_by:?} filter {f:?}"),
                );
            }
            for scope in [AggregateScope::MatchedPopulation, AggregateScope::GroupHits] {
                for base in [
                    GroupBySpec::new("doc", 4).with_group_size(2),
                    GroupBySpec::new("note", 3),
                    GroupBySpec::composite(vec!["tenant".into(), "cat".into()], 5)
                        .with_null_policy(GroupNullPolicy::Singleton),
                ] {
                    let spec = with_aggregates(base, scope);
                    let got = col.query_bm25_grouped(&rank_by, f, &spec).unwrap();
                    assert_grouped(
                        &got,
                        &ranking,
                        |h| h.id,
                        docs,
                        &spec,
                        &members,
                        &format!("rank+aggs {rank_by:?} filter {f:?}"),
                    );
                }
            }
        }
    }
}

#[test]
fn query_grouped_is_exact_for_every_rank_shape() {
    let dir = TempDir::new().unwrap();
    let (mut col, mut docs) = build(&dir, false);
    check_query_grouped(&col, &docs);
    mutate(&mut col, &mut docs, false);
    check_query_grouped(&col, &docs);
}

#[test]
fn query_grouped_is_exact_when_one_group_dominates_the_top_hits() {
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(
        dir.path(),
        CollectionConfig::new(tree())
            .with_seal_rows(300)
            .with_attribute("doc", AttributeType::Uint, true)
            .with_fts_attribute(
                "body",
                AttributeType::String,
                false,
                FullTextSearchConfig::default(),
            ),
    )
    .unwrap();
    let mut docs = Docs::new();
    for id in 0..1_000u64 {
        let mut a = Attributes::new();
        // 95% of the matches belong to document 0; the rest are one chunk each.
        let doc = if id % 20 == 0 { 1 + id / 20 } else { 0 };
        a.insert("doc".into(), AttributeValue::Uint(doc));
        a.insert("body".into(), "needle needle needle".to_string().into());
        col.upsert(id, Some(&[0.0; 4]), a.clone()).unwrap();
        docs.insert(id, a);
    }
    let rank_by = RankBy::bm25("body", "needle");
    let ranking = col.query(&rank_by, None, 1_000).unwrap();
    for (max_groups, group_size) in [(5, 1), (10, 3), (60, 2)] {
        let spec = GroupBySpec::new("doc", max_groups).with_group_size(group_size);
        let got = col.query_grouped(&rank_by, None, &spec).unwrap();
        assert_grouped(
            &got,
            &ranking,
            |h| h.id,
            &docs,
            &spec,
            &[],
            "dominant group",
        );
        // 50 single-chunk documents plus document 0.
        assert_eq!(got.groups.len(), max_groups.min(51));
    }
    // The search had to expand past its first prefix.
    let spec = GroupBySpec::new("doc", 10).with_group_size(1);
    let (_, trace) = col
        .run_with_trace(&QueryRequest::RankGrouped {
            rank_by: &rank_by,
            filter: None,
            group_by: &spec,
        })
        .unwrap();
    assert!(trace.stats.group_candidates_scanned > 0);
}

fn check_vector_grouped(col: &Collection, docs: &Docs) {
    let query = vector_for(123);
    let n = col.len() as usize;
    // A filter keeps the population under the exact-scan threshold, so the ungrouped ranking
    // is exact and grouped search must match the oracle.
    let filter = Filter::Gt("score".into(), ScalarValue::Int(8));
    let opts = SearchOptions::new(10, 8);
    let ranking = col
        .search(&query, SearchOptions::new(n, 8), Some(&filter))
        .unwrap();
    let members = population(col, docs, Some(&filter));
    for spec in group_specs() {
        let got = col
            .search_grouped(&query, opts, Some(&filter), &spec)
            .unwrap();
        assert_grouped(
            &got,
            &ranking,
            |h| h.id,
            docs,
            &spec,
            &members,
            "vector exact scan",
        );
    }
    for scope in [AggregateScope::MatchedPopulation, AggregateScope::GroupHits] {
        for base in [
            GroupBySpec::new("doc", 5).with_group_size(2),
            GroupBySpec::new("note", 3),
            GroupBySpec::composite(vec!["tenant".into(), "cat".into()], 4)
                .with_null_policy(GroupNullPolicy::Singleton),
        ] {
            let spec = with_aggregates(base, scope);
            let got = col
                .search_grouped(&query, opts, Some(&filter), &spec)
                .unwrap();
            assert_grouped(
                &got,
                &ranking,
                |h| h.id,
                docs,
                &spec,
                &members,
                "vector aggs",
            );
        }
    }

    // Unfiltered ANN is approximate: check structure and agreement with the best hits.
    let spec = GroupBySpec::new("doc", 8).with_group_size(2);
    let got = col
        .search_grouped(
            &query,
            SearchOptions::new(10, 32).with_rerank(64),
            None,
            &spec,
        )
        .unwrap();
    assert_eq!(got.groups.len(), 8);
    let mut seen = HashSet::new();
    let mut last_best = f32::NEG_INFINITY;
    for g in &got.groups {
        assert!(
            seen.insert(format!("{:?}", g.key)),
            "duplicate group {:?}",
            g.key
        );
        assert!(!g.hits.is_empty() && g.hits.len() <= 2);
        assert!(g.hits.windows(2).all(|w| w[0].distance <= w[1].distance));
        assert!(g.hits[0].distance >= last_best);
        last_best = g.hits[0].distance;
        for h in &g.hits {
            assert_eq!(key_of(docs, h.id, &spec.attrs), g.key);
        }
    }
    // The nearest vector (distance zero) is stored by doc 123, whose group must come first.
    assert_eq!(got.groups[0].key, vec![ScalarValue::Uint(123 / 5)]);
    assert_eq!(got.groups[0].hits[0].id, 123);
}

#[test]
fn search_grouped_matches_exact_ranking_and_ann_is_well_formed() {
    let dir = TempDir::new().unwrap();
    let (mut col, mut docs) = build(&dir, true);
    check_vector_grouped(&col, &docs);
    mutate(&mut col, &mut docs, true);
    check_vector_grouped(&col, &docs);
}

#[test]
fn search_grouped_with_chunked_documents_dedupes() {
    // The RAG case: many chunks per document, nearby chunks of one document crowd the top.
    let dir = TempDir::new().unwrap();
    let mut col = Collection::open(
        dir.path(),
        CollectionConfig::new(tree()).with_attribute("doc", AttributeType::Uint, false),
    )
    .unwrap();
    for id in 0..600u64 {
        let doc = if id < 400 { 0 } else { id };
        let mut a = Attributes::new();
        a.insert("doc".into(), AttributeValue::Uint(doc));
        // Document 0's chunks are all near the query; the others are spread out.
        let v = if id < 400 {
            vec![0.0, 0.0, 0.0, (id as f32) * 1e-3]
        } else {
            vec![(id - 399) as f32, 1.0, 0.0, 0.0]
        };
        col.upsert(id, Some(&v), a).unwrap();
    }
    let spec = GroupBySpec::new("doc", 5);
    let got = col
        .search_grouped(&[0.0; 4], SearchOptions::new(5, 16), None, &spec)
        .unwrap();
    let keys: Vec<_> = got.groups.iter().map(|g| g.key[0].clone()).collect();
    assert_eq!(keys.len(), 5);
    assert_eq!(keys[0], ScalarValue::Uint(0));
    let unique: HashSet<_> = keys.iter().map(|k| format!("{k:?}")).collect();
    assert_eq!(unique.len(), 5, "{keys:?}");
}

#[test]
fn hybrid_search_grouped_collapses_fused_hits() {
    let dir = TempDir::new().unwrap();
    let (col, docs) = build(&dir, true);
    let query = vector_for(40);
    let rank_by = RankBy::bm25("body", "alpha");
    let filter = Filter::Gt("score".into(), ScalarValue::Int(8));
    let opts = HybridSearchOptions::new(10, SearchOptions::new(10, 8));
    for scope in [AggregateScope::MatchedPopulation, AggregateScope::GroupHits] {
        for policy in [
            GroupNullPolicy::Group,
            GroupNullPolicy::Exclude,
            GroupNullPolicy::Singleton,
        ] {
            let spec = with_aggregates(
                GroupBySpec::composite(vec!["tenant".into(), "doc".into()], 6)
                    .with_group_size(2)
                    .with_null_policy(policy),
                scope,
            );
            let got = col
                .hybrid_search_grouped(&query, &rank_by, opts, Some(&filter), &spec)
                .unwrap();
            assert!(got.groups.len() <= 6);
            let mut seen = HashSet::new();
            for g in &got.groups {
                if !(policy == GroupNullPolicy::Singleton && null_keyed(&g.key)) {
                    assert!(
                        seen.insert(format!("{:?}", g.key)),
                        "duplicate group {:?}",
                        g.key
                    );
                }
                assert!(g.hits.len() <= 2 && !g.hits.is_empty());
                for h in &g.hits {
                    assert_eq!(key_of(&docs, h.id, &spec.attrs), g.key);
                }
                assert!(g.hits.windows(2).all(|w| w[0].score >= w[1].score));
                assert_eq!(g.aggregates.len(), all_specs().len());
            }
            assert!(
                got.groups
                    .windows(2)
                    .all(|w| w[0].hits[0].score >= w[1].hits[0].score),
                "groups ordered by best fused hit"
            );
            if policy == GroupNullPolicy::Exclude {
                assert!(got.groups.iter().all(|g| !null_keyed(&g.key)));
            }
        }
    }
    // The first group holds the overall best fused hit.
    let plain = col
        .hybrid_search(
            &query,
            &rank_by,
            HybridSearchOptions::new(1, SearchOptions::new(10, 8)),
            Some(&filter),
        )
        .unwrap();
    let spec = GroupBySpec::new("doc", 3);
    let got = col
        .hybrid_search_grouped(&query, &rank_by, opts, Some(&filter), &spec)
        .unwrap();
    assert_eq!(got.groups[0].hits[0].id, plain[0].id);
}

#[test]
fn grouped_search_validation_and_edge_cases() {
    let dir = TempDir::new().unwrap();
    let (col, _) = build(&dir, true);
    let rank_by = RankBy::bm25("body", "alpha");
    let order = [OrderBySpec::asc("score")];
    let bad = [
        GroupBySpec::composite(vec![], 3),
        GroupBySpec::new("nope", 3),
        GroupBySpec::new("tags", 3),
        GroupBySpec::composite(vec!["doc".into(), "doc".into()], 3),
        GroupBySpec::new("doc", 3).with_group_size(0),
        GroupBySpec::new("doc", 3).with_oversample_factor(0.5),
        GroupBySpec::new("doc", 3).with_oversample_factor(f32::INFINITY),
        GroupBySpec::new("doc", 3).with_aggregates(vec![AggregateSpec::sum("note")]),
        GroupBySpec::new("doc", 3)
            .with_aggregates(vec![AggregateSpec::count(), AggregateSpec::count()]),
    ];
    for spec in &bad {
        let is_err = |r: Result<_, TreeError>| matches!(r, Err(TreeError::InvalidQuery(_)));
        assert!(
            is_err(
                col.search_grouped(&[0.0; 4], SearchOptions::new(3, 4), None, spec)
                    .map(|_| ())
            ),
            "{spec:?}"
        );
        assert!(
            is_err(col.query_grouped(&rank_by, None, spec).map(|_| ())),
            "{spec:?}"
        );
        assert!(
            is_err(col.order_by_grouped(&order, None, spec).map(|_| ())),
            "{spec:?}"
        );
        assert!(
            is_err(
                col.hybrid_search_grouped(
                    &[0.0; 4],
                    &rank_by,
                    HybridSearchOptions::new(3, SearchOptions::new(3, 4)),
                    None,
                    spec
                )
                .map(|_| ())
            ),
            "{spec:?}"
        );
    }
    // max_groups == 0 is an empty response, not an error.
    let zero = GroupBySpec::new("doc", 0);
    assert!(
        col.query_grouped(&rank_by, None, &zero)
            .unwrap()
            .groups
            .is_empty()
    );
    assert!(
        col.order_by_grouped(&order, None, &zero)
            .unwrap()
            .groups
            .is_empty()
    );
    assert!(
        col.search_grouped(&[0.0; 4], SearchOptions::new(3, 4), None, &zero)
            .unwrap()
            .groups
            .is_empty()
    );
    // A filter that matches nothing yields no groups.
    let none = Filter::Eq("tenant".into(), "nope".into());
    let spec = GroupBySpec::new("doc", 3).with_aggregates(vec![AggregateSpec::count()]);
    assert!(
        col.order_by_grouped(&order, Some(&none), &spec)
            .unwrap()
            .groups
            .is_empty()
    );
    assert!(
        col.query_grouped(&rank_by, Some(&none), &spec)
            .unwrap()
            .groups
            .is_empty()
    );
    // An empty collection is also fine.
    let empty = Collection::open(TempDir::new().unwrap().path(), config(true)).unwrap();
    assert!(
        empty
            .query_grouped(&rank_by, None, &spec)
            .unwrap()
            .groups
            .is_empty()
    );
    assert!(
        empty
            .search_grouped(&[0.0; 4], SearchOptions::new(3, 4), None, &spec)
            .unwrap()
            .groups
            .is_empty()
    );
}

#[test]
fn grouped_requests_explain_and_trace() {
    let dir = TempDir::new().unwrap();
    let (col, _) = build(&dir, true);
    let query = vector_for(7);
    let rank_by = RankBy::bm25("body", "alpha");
    let order = [OrderBySpec::asc("score")];
    let filter = Filter::Gt("score".into(), ScalarValue::Int(8));
    let spec = GroupBySpec::new("doc", 4)
        .with_group_size(2)
        .with_aggregates(vec![AggregateSpec::count(), AggregateSpec::avg("price")]);
    let opts = SearchOptions::new(10, 8);
    let hybrid = HybridSearchOptions::new(10, opts);
    let requests = [
        QueryRequest::SearchGrouped {
            vector: &query,
            options: opts,
            filter: Some(&filter),
            group_by: &spec,
        },
        QueryRequest::RankGrouped {
            rank_by: &rank_by,
            filter: Some(&filter),
            group_by: &spec,
        },
        QueryRequest::OrderByGrouped {
            order_by: &order,
            filter: Some(&filter),
            group_by: &spec,
        },
        QueryRequest::HybridGrouped {
            vector: &query,
            rank_by: &rank_by,
            options: hybrid,
            filter: Some(&filter),
            group_by: &spec,
        },
    ];
    for request in &requests {
        let report = col.explain(request).unwrap().to_string();
        assert!(
            report.contains("GroupBy [doc] max_groups=4 group_size=2"),
            "{report}"
        );
        assert!(
            report.contains("aggregates [count, avg(price)]"),
            "{report}"
        );
        let (output, trace) = col.run_with_trace(request).unwrap();
        assert!(trace.stats.group_strategy.is_some());
        assert!(trace.stats.group_candidates_scanned > 0);
        let groups = match output {
            QueryOutput::SearchGrouped(r) => r.groups.len(),
            QueryOutput::RankGrouped(r) => r.groups.len(),
            QueryOutput::OrderByGrouped(r) => r.groups.len(),
            QueryOutput::HybridGrouped(r) => r.groups.len(),
            other => panic!("unexpected output {other:?}"),
        };
        assert_eq!(groups, 4);
    }
    // The traced output equals the direct call.
    let (output, _) = col.run_with_trace(&requests[2]).unwrap();
    let direct = col.order_by_grouped(&order, Some(&filter), &spec).unwrap();
    assert!(matches!(output, QueryOutput::OrderByGrouped(r) if r == direct));
    // An invalid spec is rejected while planning.
    let bad = GroupBySpec::new("tags", 4);
    assert!(
        col.explain(&QueryRequest::OrderByGrouped {
            order_by: &order,
            filter: None,
            group_by: &bad,
        })
        .is_err()
    );
}

#[test]
fn randomized_grouped_parity_across_entry_points() {
    use rand::rngs::SmallRng;
    use rand::seq::IndexedRandom;
    use rand::{Rng, SeedableRng};

    let dir = TempDir::new().unwrap();
    let (mut col, mut docs) = build(&dir, false);
    mutate(&mut col, &mut docs, false);
    col.seal().unwrap();

    let key_pool = [
        "doc", "tenant", "cat", "note", "region", "flag", "price", "score",
    ];
    let policies = [
        GroupNullPolicy::Group,
        GroupNullPolicy::Exclude,
        GroupNullPolicy::Singleton,
    ];
    let orders: Vec<Vec<OrderBySpec>> = vec![
        vec![OrderBySpec::asc("score")],
        vec![OrderBySpec::desc("doc"), OrderBySpec::asc("price")],
        vec![
            OrderBySpec::desc("cat"),
            OrderBySpec::asc("score").with_nulls(NullsOrder::First),
        ],
    ];
    let ranks = rank_exprs();
    let filters = filters();
    let mut rng = SmallRng::seed_from_u64(0x0067_09B7);
    for round in 0..60 {
        let width = rng.random_range(1..=3);
        let attrs: Vec<String> = key_pool
            .choose_multiple(&mut rng, width)
            .map(|s| s.to_string())
            .collect();
        let mut spec = GroupBySpec::composite(attrs, rng.random_range(1..=25))
            .with_group_size(rng.random_range(1..=4))
            .with_null_policy(*policies.choose(&mut rng).unwrap());
        if rng.random_bool(0.5) {
            let mut aggs = all_specs();
            aggs.truncate(rng.random_range(1..=aggs.len()));
            spec = spec
                .with_aggregates(aggs)
                .with_aggregate_scope(if rng.random_bool(0.5) {
                    AggregateScope::MatchedPopulation
                } else {
                    AggregateScope::GroupHits
                });
        }
        let filter = filters.choose(&mut rng).unwrap().as_ref();
        let members = population(&col, &docs, filter);
        let ctx = format!("round {round}");
        if rng.random_bool(0.5) {
            let order_by = orders.choose(&mut rng).unwrap();
            let ranking = col.query_ordered(order_by, filter, N as usize).unwrap();
            let got = col.order_by_grouped(order_by, filter, &spec).unwrap();
            assert_grouped(&got, &ranking, |h| h.id, &docs, &spec, &members, &ctx);
        } else {
            let rank_by = ranks.choose(&mut rng).unwrap();
            let ranking = col.query(rank_by, filter, N as usize).unwrap();
            let matched: HashSet<DocId> = ranking.iter().map(|h| h.id).collect();
            let members: Vec<DocId> = members
                .into_iter()
                .filter(|i| matched.contains(i))
                .collect();
            let got = col.query_grouped(rank_by, filter, &spec).unwrap();
            assert_grouped(&got, &ranking, |h| h.id, &docs, &spec, &members, &ctx);
        }
    }
}
