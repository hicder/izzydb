//! Golden plan reports and snapshot consistency.

use std::sync::Arc;

use izzydb_core::config::{DistanceMetric, TreeConfig};
use izzydb_core::filter::Filter;
use izzydb_core::group_by::{AggregateSpec, GroupAggregateSpec, GroupBySpec};
use izzydb_core::rank::{OrderBySpec, RankBy};
use izzydb_core::schema::{AttributeType, Attributes, CollectionConfig, ScalarValue};
use izzydb_storage::TxContext;
use izzydb_storage::codec::SegmentState;
use tempfile::TempDir;

use super::test_hooks;
use super::{
    CostParams, ExecStats, FilterQuery, PlanNode, Renderer, plan_lexical, plan_order, plan_vector,
};
use crate::segments::SegmentStore;
use crate::{
    Collection, Document, FacetSpec, FullTextSearchConfig, HybridSearchOptions, QueryOutput,
    QueryRequest, SearchOptions,
};

const DIM: usize = 4;

fn config() -> CollectionConfig {
    let mut tree = TreeConfig::new(DIM, DistanceMetric::L2Squared);
    tree.min_leaf_size = 4;
    tree.max_leaf_size = 16;
    CollectionConfig::new(tree)
        .with_seal_rows(256)
        .with_attribute("tenant", AttributeType::String, true)
        .with_attribute("price", AttributeType::Float, true)
        .with_attribute("stock", AttributeType::Uint, true)
        .with_fts_attribute(
            "body",
            AttributeType::String,
            false,
            FullTextSearchConfig::default(),
        )
}

/// 600 rows: two sealed segments and one open one.
fn fixture(dir: &TempDir) -> Collection {
    let mut collection = Collection::open(dir.path(), config()).unwrap();
    let docs: Vec<Document> = (0..600u64)
        .map(|id| {
            let mut attributes = Attributes::new();
            attributes.insert("tenant".into(), format!("t{}", id % 10).into());
            attributes.insert("price".into(), ((id % 100) as f64).into());
            attributes.insert("stock".into(), (id % 3).into());
            let body = if id % 4 == 0 { "alpha beta" } else { "beta" };
            attributes.insert("body".into(), body.into());
            Document {
                id,
                embedding: Some(
                    (0..DIM)
                        .map(|d| ((id * 31 + d as u64) % 97) as f32)
                        .collect(),
                ),
                attributes,
            }
        })
        .collect();
    collection.upsert_batch(&docs).unwrap();
    collection
}

fn eq_tenant(n: u32) -> Filter {
    Filter::Eq("tenant".into(), format!("t{n}").into())
}

fn explain(collection: &Collection, request: QueryRequest<'_>) -> String {
    collection.explain(&request).unwrap().to_string()
}

#[track_caller]
fn assert_plan(actual: String, expected: &str) {
    assert_eq!(
        actual.trim_end(),
        expected.trim_matches('\n'),
        "plan changed; actual:\n{actual}"
    );
}

/// Seal the open segment through the raw storage handle, as a concurrent maintenance pass
/// would, while a query holds `&Collection`.
fn seal_open_segment_later(collection: &Collection) {
    let storage = Arc::clone(&collection.storage);
    let schema = collection.schema.clone();
    let manifest = collection.manifest.clone();
    let ann_meta = collection.ann_meta.clone();
    let mut internal = collection.internal_cache.clone();
    let mut leaf_parent = collection.leaf_parent.clone();
    let segments = SegmentStore::new(256, false, false);
    test_hooks::set_between_plan_and_exec(move || {
        let open = manifest.open_segment.expect("fixture has an open segment");
        let mut tx = TxContext::new(
            &storage,
            &mut internal,
            &mut leaf_parent,
            manifest,
            ann_meta,
        );
        segments.seal(&mut tx, &schema, open, &[]).unwrap();
        tx.commit().unwrap();
        let snap = storage.segment_snapshot();
        assert_eq!(snap.get(open).unwrap().meta.state, SegmentState::Sealed);
    });
}

#[test]
fn seal_between_plan_and_execution_does_not_change_results() {
    let filter = Filter::And(vec![eq_tenant(3), Filter::Lt("price".into(), 60.0.into())]);
    let order = [OrderBySpec::asc("price")];
    let rank = RankBy::bm25("body", "alpha");
    let query = [1.0, 2.0, 3.0, 4.0];
    let group = GroupBySpec::new("stock", 2)
        .with_group_size(3)
        .with_aggregates(vec![AggregateSpec::count(), AggregateSpec::avg("price")]);
    let aggregate = GroupAggregateSpec::new(
        vec!["stock".into()],
        vec![AggregateSpec::count(), AggregateSpec::sum("price")],
    );
    let requests = [
        QueryRequest::Filter { filter: &filter },
        QueryRequest::SearchGrouped {
            vector: &query,
            options: SearchOptions::new(5, 4),
            filter: Some(&filter),
            group_by: &group,
        },
        QueryRequest::RankGrouped {
            rank_by: &rank,
            filter: Some(&filter),
            group_by: &group,
        },
        QueryRequest::OrderByGrouped {
            order_by: &order,
            filter: Some(&filter),
            group_by: &group,
        },
        QueryRequest::GroupAggregate {
            filter: Some(&filter),
            spec: &aggregate,
        },
        QueryRequest::Search {
            vector: &query,
            options: SearchOptions::new(5, 4),
            filter: Some(&filter),
        },
        QueryRequest::OrderBy {
            order_by: &order,
            filter: Some(&filter),
            top_k: 7,
        },
        QueryRequest::Rank {
            rank_by: &rank,
            filter: Some(&filter),
            top_k: 7,
        },
    ];
    for request in requests {
        let dir = TempDir::new().unwrap();
        let collection = fixture(&dir);
        let before = format!("{:?}", collection.run_with_trace(&request).unwrap().0);
        let planned_on = collection.segment_snapshot();
        seal_open_segment_later(&collection);
        let (output, _) = collection.run_with_trace(&request).unwrap();
        assert!(
            !test_hooks::is_pending(),
            "hook did not fire for {request:?}"
        );
        assert!(
            !Arc::ptr_eq(&planned_on, &collection.segment_snapshot()),
            "seal did not publish a new segment table"
        );
        assert_eq!(format!("{output:?}"), before, "{request:?}");
    }
}

#[test]
fn filter_resolution_matches_brute_force() {
    let dir = TempDir::new().unwrap();
    let collection = fixture(&dir);
    let filter = Filter::And(vec![eq_tenant(3), Filter::Lt("price".into(), 60.0.into())]);
    let (QueryOutput::Filter(ids), trace) = collection
        .run_with_trace(&QueryRequest::Filter { filter: &filter })
        .unwrap()
    else {
        panic!("filter request must return ids");
    };
    let expected: Vec<u64> = (0..600)
        .filter(|id| id % 10 == 3 && id % 100 < 60)
        .collect();
    assert_eq!(ids, expected);
    assert!(!trace.stats.nodes.is_empty());
    let root = trace.stats.nodes.last().unwrap();
    assert_eq!(root.actual, expected.len() as u64);
}

#[test]
fn golden_filter_sources() {
    let dir = TempDir::new().unwrap();
    let collection = fixture(&dir);
    let filter = Filter::And(vec![
        eq_tenant(3),
        Filter::Lt("price".into(), 60.0.into()),
        Filter::Not(Box::new(Filter::Eq("stock".into(), 1u64.into()))),
    ]);
    assert_plan(
        explain(&collection, QueryRequest::Filter { filter: &filter }),
        r#"
Filter (tenant = "t3" AND price < 60.0 AND NOT stock = 1)
└─ Intersect  est 60
   ├─ Postings tenant = "t3"  est 60
   ├─ Range price < 60.0  est 360  [open: Postings x1, sealed+cols: Postings x2, pruned 0]
   └─ Complement  est 400
      └─ Postings stock = 1  est 200
"#,
    );
    let union = Filter::Or(vec![
        eq_tenant(1),
        Filter::In("tenant".into(), vec![ScalarValue::Null, "t2".into()]),
    ]);
    assert_plan(
        explain(&collection, QueryRequest::Filter { filter: &union }),
        r#"
Filter (tenant = "t1" OR tenant IN [null, "t2"])
└─ Union  est 120
   ├─ Postings tenant = "t1"  est 60
   └─ Postings tenant IN [null, "t2"]  est 60
"#,
    );
}

#[test]
fn golden_vector_plans() {
    let dir = TempDir::new().unwrap();
    let collection = fixture(&dir);
    let query = [1.0, 2.0, 3.0, 4.0];
    let options = SearchOptions::new(5, 4);
    // `body` is not leaf-colocated, so these take the posting path.
    let fts = Filter::ContainsAllTokens {
        attr: "body".into(),
        query: "alpha".into(),
        last_as_prefix: false,
    };
    // `price` is leaf-colocated.
    let leaf = Filter::Lt("price".into(), 60.0.into());
    let cases = [
        (
            None,
            r#"
Vector k=5 beam=4 nprobe=4 internal_beam=4 rerank_cap=8
└─ Unfiltered
"#,
        ),
        (
            Some(&fts),
            r#"
Vector k=5 beam=4 nprobe=4 internal_beam=4 rerank_cap=8
└─ Adaptive
   ├─ source: Fts body AllTokens "alpha"  est 150
   ├─ rows <= 4096: ExactScan
   ├─ rows <= 200000, sel <= 0.015: RabitqScan
   ├─ sel <= 0.5: MaskedTraversal sel=population mask=rows summary_pruning=off
   ├─ all rows: Unfiltered
   └─ otherwise: PostFilter sel=population verifier=seed
"#,
        ),
        (
            Some(&leaf),
            r#"
Vector k=5 beam=4 nprobe=4 internal_beam=4 rerank_cap=8
└─ Adaptive
   ├─ source: Range price < 60.0  est 360  [open: Postings x1, sealed+cols: Postings x2, pruned 0]
   ├─ rows <= 4096: ExactScan
   ├─ rows <= 200000, sel <= 0.015: RabitqScan
   ├─ all rows: Unfiltered
   └─ otherwise: PostFilter sel=0.6000 verifier=leaf columns
"#,
        ),
    ];
    for (filter, expected) in cases {
        assert_plan(
            explain(
                &collection,
                QueryRequest::Search {
                    vector: &query,
                    options,
                    filter,
                },
            ),
            expected,
        );
    }
}

#[test]
fn golden_order_rank_facet_and_hybrid_plans() {
    let dir = TempDir::new().unwrap();
    let collection = fixture(&dir);
    let order = [OrderBySpec::desc("price")];
    let filter = eq_tenant(3);
    assert_plan(
        explain(
            &collection,
            QueryRequest::OrderBy {
                order_by: &order,
                filter: Some(&filter),
                top_k: 5,
            },
        ),
        r#"
OrderBy [price Desc nulls Last] top_k=5
└─ Adaptive
   ├─ source: Postings tenant = "t3"  est 60
   ├─ rows <= 8192: InMemorySort
   │  └─ population: (adaptive input)
   ├─ all rows: StreamPostings
   │  └─ population: AllLive  est 600
   └─ otherwise: StreamPostings
      └─ population: (adaptive input)
"#,
    );
    let lexical = RankBy::bm25("body", "alpha");
    let boosted = RankBy::Product(vec![
        lexical.clone(),
        RankBy::Sum(vec![
            RankBy::Const(1.0),
            RankBy::Filter(Box::new(filter.clone())),
        ]),
    ]);
    let monotone = RankBy::Attribute {
        attr: "price".into(),
        missing: 0.0,
    };
    let general = RankBy::Sum(vec![
        monotone.clone(),
        RankBy::Filter(Box::new(filter.clone())),
    ]);
    let cases = [
        (
            &lexical,
            r#"
Rank top_k=5
└─ Lexical (MAXSCORE)
   └─ mask: Postings tenant = "t3"  est 60
"#,
        ),
        (
            &boosted,
            r#"
Rank top_k=5
└─ Rescored
   ├─ Lexical (MAXSCORE)
   │  └─ mask: Postings tenant = "t3"  est 60
   └─ filter leaf tenant = "t3": row set if <= 1048576 rows, else per row
      └─ Postings tenant = "t3"  est 60
"#,
        ),
        (
            &monotone,
            r#"
Rank top_k=5
└─ MonotoneStream price desc
   └─ population: Postings tenant = "t3"  est 60
"#,
        ),
        (
            &general,
            r#"
Rank top_k=5
└─ RankGeneral
   ├─ candidates: Postings tenant = "t3"  est 60
   └─ filter leaf tenant = "t3": row set if <= 1048576 rows, else per row
      └─ Postings tenant = "t3"  est 60
"#,
        ),
    ];
    for (rank_by, expected) in cases {
        assert_plan(
            explain(
                &collection,
                QueryRequest::Rank {
                    rank_by,
                    filter: Some(&filter),
                    top_k: 5,
                },
            ),
            expected,
        );
    }
    let negated = Filter::NotEq("tenant".into(), "t3".into());
    let facets = [
        FacetSpec::terms("tenant"),
        FacetSpec::terms("stock").exclude_self(),
    ];
    let cases = [
        (
            None,
            r#"
Facet specs=2
└─ Facets
   └─ group [tenant, stock]
      └─ Facet global
"#,
        ),
        (
            Some(&negated),
            r#"
Facet specs=2
└─ Facets
   └─ group [tenant, stock]
      └─ Adaptive
         ├─ source: Postings tenant = "t3"  est 60
         ├─ rows <= 2048: Facet complement
         │  └─ excluded: (adaptive input)
         ├─ all rows: Adaptive
         │  ├─ source: Materialize
         │  │  └─ Complement  est 540
         │  │     └─ Postings tenant = "t3"  est 60
         │  ├─ rows <= 2048: Facet docs
         │  │  └─ population: (adaptive input)
         │  └─ otherwise: Facet leaf_masks_views
         │     └─ population: (adaptive input)
         ├─ no rows: Facet complement
         │  └─ excluded: Empty
         └─ otherwise: Adaptive
            ├─ source: Materialize
            │  └─ Complement  est 540
            │     └─ Postings tenant = "t3"  est 60
            ├─ rows <= 2048: Facet docs
            │  └─ population: (adaptive input)
            └─ otherwise: Facet leaf_masks_views
               └─ population: (adaptive input)
"#,
        ),
    ];
    for (facet_filter, expected) in cases {
        assert_plan(
            explain(
                &collection,
                QueryRequest::Facet {
                    filter: facet_filter,
                    facets: &facets,
                },
            ),
            expected,
        );
    }
    let query = [1.0, 2.0, 3.0, 4.0];
    assert_plan(
        explain(
            &collection,
            QueryRequest::Hybrid {
                vector: &query,
                rank_by: &lexical,
                options: HybridSearchOptions::new(5, SearchOptions::new(5, 4)),
                filter: Some(&filter),
            },
        ),
        r#"
Hybrid k=5 vector_k=5 bm25_candidates=20 nprobe=4 internal_beam=4 rerank_cap=8
└─ Hybrid
   ├─ shared filter: Postings tenant = "t3"  est 60
   ├─ vector leg: Adaptive
   │  ├─ source: Postings tenant = "t3"  est 60
   │  ├─ rows <= 4096: ExactScan
   │  ├─ rows <= 200000, sel <= 0.015: RabitqScan
   │  ├─ sel <= 0.5: MaskedTraversal sel=population mask=rows summary_pruning=off
   │  ├─ all rows: Unfiltered
   │  └─ otherwise: PostFilter sel=population verifier=seed
   └─ lexical leg: Lexical (MAXSCORE)
      └─ mask: Postings tenant = "t3"  est 60
"#,
    );
}

/// Plans that need an estimate above the materialization limit or a wide range, which a small
/// fixture reaches only with lowered thresholds.
#[test]
fn golden_lazy_and_bit_sliced_plans() {
    let dir = TempDir::new().unwrap();
    let mut collection =
        Collection::open(dir.path(), config().with_bit_sliced_index(true)).unwrap();
    let source = TempDir::new().unwrap();
    let docs = fixture(&source)
        .get_batch(&(0..600).collect::<Vec<_>>())
        .unwrap();
    collection
        .upsert_batch(&docs.into_iter().flatten().collect::<Vec<_>>())
        .unwrap();
    let params = CostParams {
        materialize_min: 100,
        materialize_div: 1_000,
        bsi_min_distinct: 4,
        exact_scan_max: 8,
        order_in_memory_max: 8,
        ..CostParams::DEFAULT
    };
    let index = collection.vector_index().unwrap();
    let ctx = index
        .context(
            &collection.storage,
            &collection.schema,
            &collection.fts_index,
        )
        .unwrap();
    let renderer = Renderer::new(&ctx);
    // Selective tenant postings seed a residual over the broad price range.
    let seeded = Filter::And(vec![eq_tenant(3), Filter::Lt("price".into(), 90.0.into())]);
    let seeded = FilterQuery::new(&ctx, params, &seeded).unwrap();
    let options = SearchOptions::new(5, 4).with_exact_scan_threshold(8);
    let report = |plan: &PlanNode| renderer.report("plan".into(), plan).to_string();
    assert_plan(
        report(&plan_vector(&ctx, &params, &options, Some(&seeded)).unwrap()),
        r#"
plan
└─ Adaptive
   ├─ source: Residual price < 90.0  [open: RowView, sealed+cols: ColumnBlocks]  est 60
   │  └─ input: Postings tenant = "t3"  est 60
   ├─ rows <= 8: ExactScan
   └─ otherwise: PostFilter sel=lazy estimate verifier=residual
      └─ verify: Residual price < 90.0  [open: RowView, sealed+cols: ColumnBlocks]
"#,
    );
    assert_plan(
        report(&plan_order(&ctx, &params, Some(&seeded)).unwrap()),
        r#"
plan
└─ Adaptive
   ├─ source: Residual price < 90.0  [open: RowView, sealed+cols: ColumnBlocks]  est 60
   │  └─ input: Postings tenant = "t3"  est 60
   ├─ rows <= 8: InMemorySort
   │  └─ population: (adaptive input)
   └─ otherwise: StreamPostings
      └─ population: (adaptive input)
"#,
    );
    assert_plan(
        report(&plan_lexical(&ctx, Some(&seeded)).unwrap()),
        r#"
plan
└─ Lexical (MAXSCORE)
   ├─ mask: Postings tenant = "t3"  est 60
   └─ post-filter: Residual price < 90.0  [open: RowView, sealed+cols: ColumnBlocks]
"#,
    );

    // A narrow estimate over many distinct values reads the bit-sliced index.
    let narrow = Filter::And(vec![
        Filter::Gte("price".into(), 10.0.into()),
        Filter::Lt("price".into(), 22.0.into()),
    ]);
    let narrow = FilterQuery::new(&ctx, params, &narrow).unwrap();
    let source = narrow.source(&ctx).unwrap();
    assert_plan(
        renderer.source_report("source".into(), source).to_string(),
        r#"
source
└─ Range (price >= 10.0 AND price < 22.0)  est 72  [open: Postings x1, sealed+cols: Bsi x2, pruned 0]
"#,
    );
    let mut stats = ExecStats::default();
    let rows = narrow
        .execute(&ctx, &mut stats)
        .unwrap()
        .rows()
        .unwrap()
        .len();
    assert_eq!(rows, 72);
    assert_eq!(stats.bsi_segments_evaluated, 2);
}

#[test]
fn golden_group_by_plans() {
    let dir = TempDir::new().unwrap();
    let collection = fixture(&dir);
    let filter = eq_tenant(3);
    let query = [1.0, 2.0, 3.0, 4.0];
    let order = [OrderBySpec::desc("price")];
    let rank = RankBy::bm25("body", "alpha");
    let group = GroupBySpec::new("stock", 2)
        .with_group_size(3)
        .with_aggregates(vec![AggregateSpec::count(), AggregateSpec::avg("price")]);
    let plain = GroupBySpec::new("tenant", 5);

    assert_plan(
        explain(
            &collection,
            QueryRequest::OrderByGrouped {
                order_by: &order,
                filter: Some(&filter),
                group_by: &group,
            },
        ),
        r#"
OrderByGrouped [price Desc nulls Last]
└─ GroupBy [stock] max_groups=2 group_size=3 null=Group exact stream
   ├─ inner: Adaptive
   │  ├─ source: Postings tenant = "t3"  est 60
   │  ├─ rows <= 8192: InMemorySort
   │  │  └─ population: (adaptive input)
   │  ├─ all rows: StreamPostings
   │  │  └─ population: AllLive  est 600
   │  └─ otherwise: StreamPostings
   │     └─ population: (adaptive input)
   └─ aggregates [count, avg(price)] over matched population via key filter
"#,
    );
    assert_plan(
        explain(
            &collection,
            QueryRequest::RankGrouped {
                rank_by: &rank,
                filter: None,
                group_by: &plain,
            },
        ),
        r#"
RankGrouped
└─ GroupBy [tenant] max_groups=5 group_size=1 null=Group exact prefix x4
   └─ inner: Lexical (MAXSCORE)
"#,
    );
    assert_plan(
        explain(
            &collection,
            QueryRequest::SearchGrouped {
                vector: &query,
                options: SearchOptions::new(10, 4),
                filter: Some(&filter),
                group_by: &group,
            },
        ),
        r#"
SearchGrouped k=10 beam=4 nprobe=4 internal_beam=4 rerank_cap=8
└─ GroupBy [stock] max_groups=2 group_size=3 null=Group oversample x4 rounds<=3
   ├─ inner: Adaptive
   │  ├─ source: Postings tenant = "t3"  est 60
   │  ├─ rows <= 4096: ExactScan
   │  ├─ rows <= 200000, sel <= 0.015: RabitqScan
   │  ├─ sel <= 0.5: MaskedTraversal sel=population mask=rows summary_pruning=off
   │  ├─ all rows: Unfiltered
   │  └─ otherwise: PostFilter sel=population verifier=seed
   └─ aggregates [count, avg(price)] over matched population via key filter
"#,
    );
    assert_plan(
        explain(
            &collection,
            QueryRequest::HybridGrouped {
                vector: &query,
                rank_by: &rank,
                options: HybridSearchOptions::new(5, SearchOptions::new(10, 4)),
                filter: None,
                group_by: &plain,
            },
        ),
        r#"
HybridGrouped vector_k=32 bm25_candidates=32
└─ GroupBy [tenant] max_groups=5 group_size=1 null=Group oversample x4 rounds<=3
   └─ inner: Hybrid
      ├─ vector leg: Unfiltered
      └─ lexical leg: Lexical (MAXSCORE)
"#,
    );
    let counts = GroupAggregateSpec::new(vec!["tenant".into()], vec![AggregateSpec::count()]);
    let sums = GroupAggregateSpec::new(
        vec!["tenant".into(), "stock".into()],
        vec![AggregateSpec::sum("price")],
    );
    assert_plan(
        explain(
            &collection,
            QueryRequest::GroupAggregate {
                filter: None,
                spec: &counts,
            },
        ),
        r#"
GroupAggregate [tenant] aggregates=1
└─ GroupAgg global_counts
"#,
    );
    assert_plan(
        explain(
            &collection,
            QueryRequest::GroupAggregate {
                filter: Some(&filter),
                spec: &counts,
            },
        ),
        r#"
GroupAggregate [tenant] aggregates=1
└─ Adaptive
   ├─ source: Postings tenant = "t3"  est 60
   ├─ rows <= 2048: GroupAgg hash_aggregate
   │  └─ population: (adaptive input)
   ├─ all rows: GroupAgg global_counts
   └─ otherwise: GroupAgg posting_intersect
      └─ population: Materialize
         └─ (adaptive input)
"#,
    );
    assert_plan(
        explain(
            &collection,
            QueryRequest::GroupAggregate {
                filter: Some(&filter),
                spec: &sums,
            },
        ),
        r#"
GroupAggregate [tenant, stock] aggregates=1
└─ GroupAgg hash_aggregate
   └─ population: Postings tenant = "t3"  est 60
"#,
    );
    let zero = GroupBySpec::new("tenant", 0);
    assert_plan(
        explain(
            &collection,
            QueryRequest::RankGrouped {
                rank_by: &rank,
                filter: None,
                group_by: &zero,
            },
        ),
        "RankGrouped\n└─ Empty",
    );
}
