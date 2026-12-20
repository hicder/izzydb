//! Aggregation execution: standalone `Collection::group_by` and the per-group aggregations
//! attached to grouped searches.

use std::collections::{BTreeMap, HashMap};

use izzydb_core::config::{AttrId, RowId, SegmentId};
use izzydb_core::error::{Result, TreeError};
use izzydb_core::facet::FacetSpec;
use izzydb_core::filter::Filter;
use izzydb_core::group_by::{
    AggregateKind, AggregateScope, AggregateValue, GroupAggregateSpec, GroupBySpec,
    GroupNullPolicy, GroupedAggregateResponse,
};
use izzydb_core::rowset::RowSet;
use izzydb_core::schema::{AttributeType, ScalarValue};
use izzydb_storage::column::{ColumnBlockView, ColumnDict, ColumnFsstTable};

use super::accum::{
    AggPlan, ChunkAcc, FinishedGroup, GroupAcc, PlanAttrBlock, sort_groups,
};
use super::collector::CollectedGroup;
use super::key::{
    FastHashMap, GroupKeyId, KeyEncoder, KeyInput, is_null_keyed, key_at, read_columns,
    read_columns_any_order,
};
use crate::attr_reader::ColumnReader;
use crate::collection::Collection;
use crate::facet::Population;
use crate::filter_plan::{Resolved, materialize, produce, resolve_adaptive};
use crate::planner::{
    CostParams, ExecStats, FilterQuery, GroupAggPlan, PlanContext, PlanNode, materialize_filter,
    plan_group_aggregate,
};

/// Rows read per batch while streaming a population.
const SCAN_CHUNK: usize = 1024;

/// Largest composite-key group set narrowed with a generated key filter; more groups scan the
/// whole population instead of building a very wide `OR`.
const MAX_KEY_FILTER_GROUPS: usize = 256;

/// Largest row batch scanned together; chunk-aligned batches hold one `(seg, chunk)`.
const ROW_CHUNK_MAX: usize = 65_536;

/// Call `f` with consecutive batches of `rows` in `RowId` order.
fn for_each_chunk(rows: &RowSet, mut f: impl FnMut(&[RowId]) -> Result<()>) -> Result<()> {
    let mut chunk: Vec<RowId> = Vec::with_capacity(SCAN_CHUNK);
    for row in rows.iter() {
        chunk.push(row);
        if chunk.len() == SCAN_CHUNK {
            f(&chunk)?;
            chunk.clear();
        }
    }
    if !chunk.is_empty() {
        f(&chunk)?;
    }
    Ok(())
}

/// Call `f` with consecutive batches aligned to `(segment, chunk)` boundaries, reusing each
/// chunk's dictionary across up to 256 column blocks.
fn for_each_row_chunk(
    rows: &RowSet,
    mut f: impl FnMut(&[RowId]) -> Result<()>,
) -> Result<()> {
    let mut chunk: Vec<RowId> = Vec::with_capacity(SCAN_CHUNK);
    let mut current: Option<(SegmentId, u32)> = None;
    for row in rows.iter() {
        let key = (row.seg(), row.block_idx() >> 8);
        if let Some(cur) = current
            && (cur != key || chunk.len() >= ROW_CHUNK_MAX)
        {
            f(&chunk)?;
            chunk.clear();
        }
        current = Some(key);
        chunk.push(row);
    }
    if !chunk.is_empty() {
        f(&chunk)?;
    }
    Ok(())
}

impl Collection {
    /// Plan and run a standalone grouped aggregation against `ctx`. `spec` must be validated.
    pub(crate) fn group_by_in(
        &self,
        ctx: &PlanContext<'_>,
        filter: Option<&FilterQuery>,
        spec: &GroupAggregateSpec,
        stats: &mut ExecStats,
    ) -> Result<GroupedAggregateResponse> {
        let plan = plan_group_aggregate(ctx, &CostParams::DEFAULT, filter, spec)?;
        let Resolved { node, input } = resolve_adaptive(ctx, &plan, filter, stats, |_| true)?;
        let groups = match node {
            PlanNode::Empty => Vec::new(),
            PlanNode::GroupAgg(group_plan) => {
                stats.group_strategy = Some(group_plan.name());
                match group_plan {
                    GroupAggPlan::GlobalCounts => count_groups(ctx, spec, None, stats)?,
                    GroupAggPlan::PostingIntersect { population } => {
                        let outcome = produce(ctx, population, input, filter, stats)?;
                        let rows = materialize(ctx, &outcome)?;
                        if rows.is_empty() {
                            Vec::new()
                        } else {
                            count_groups(ctx, spec, Some(&rows), stats)?
                        }
                    }
                    GroupAggPlan::HashAggregate { population } => {
                        let outcome = produce(ctx, population, input, filter, stats)?;
                        let rows = materialize(ctx, &outcome)?;
                        hash_aggregate(ctx, spec, &rows)?
                    }
                }
            }
            other => {
                return Err(TreeError::InvariantViolation(format!(
                    "group_by cannot run plan {other:?}"
                )));
            }
        };
        Ok(finish_aggregate(spec, groups))
    }
}

/// Apply `min_count`, ordering and `limit` to the groups of an aggregation.
fn finish_aggregate(
    spec: &GroupAggregateSpec,
    mut groups: Vec<FinishedGroup>,
) -> GroupedAggregateResponse {
    groups.retain(|g| g.rows >= spec.min_count.max(1));
    let total_groups = groups.len() as u64;
    let total_rows = groups.iter().map(|g| g.rows).sum();
    sort_groups(&mut groups, &spec.sort);
    if let Some(limit) = spec.limit {
        groups.truncate(limit);
    }
    GroupedAggregateResponse {
        groups: groups
            .into_iter()
            .map(|g| izzydb_core::group_by::AggregateGroup {
                key: g.key,
                aggregates: g.aggregates,
            })
            .collect(),
        total_groups,
        total_rows,
    }
}

/// Group sizes of one filterable attribute from the faceting engine, which answers from live
/// global counts when `population` is `None` and from posting intersections otherwise.
fn count_groups(
    ctx: &PlanContext<'_>,
    spec: &GroupAggregateSpec,
    population: Option<&RowSet>,
    stats: &mut ExecStats,
) -> Result<Vec<FinishedGroup>> {
    let attr = &spec.attrs[0];
    let facet = FacetSpec::terms(attr.clone())
        .with_limit(usize::MAX)
        .with_missing();
    let population = match population {
        Some(rows) => Population::RowSet(rows),
        None => Population::Query {
            filter: None,
            rank_bm: None,
        },
    };
    let (results, _) = crate::facet::compute_facets(ctx, &[facet], population, stats)?;
    let terms = results.terms(attr).ok_or_else(|| {
        TreeError::InvariantViolation(format!("terms facet for '{attr}' was not computed"))
    })?;
    let mut groups: Vec<FinishedGroup> = terms
        .buckets
        .iter()
        .map(|b| count_group(spec, b.value.clone(), b.count))
        .collect();
    if spec.null_policy == GroupNullPolicy::Group && terms.missing_count > 0 {
        groups.push(count_group(spec, ScalarValue::Null, terms.missing_count));
    }
    Ok(groups)
}

/// A group of `rows` documents sharing `key`, with aggregates derived from the count and key.
fn count_group(spec: &GroupAggregateSpec, key: ScalarValue, rows: u64) -> FinishedGroup {
    let null = matches!(key, ScalarValue::Null);
    let value = |kind: &AggregateKind| match kind {
        AggregateKind::Count => AggregateValue::Count(rows),
        AggregateKind::CountPresent(_) => AggregateValue::Count(if null { 0 } else { rows }),
        AggregateKind::Min(_) => AggregateValue::Min((!null).then(|| key.clone())),
        AggregateKind::Max(_) => AggregateValue::Max((!null).then(|| key.clone())),
        AggregateKind::Sum(_) | AggregateKind::Avg(_) => {
            unreachable!("planner routes Sum/Avg to HashAggregate")
        }
    };
    FinishedGroup {
        aggregates: spec
            .aggregates
            .iter()
            .map(|a| (a.alias.clone(), value(&a.kind)))
            .collect(),
        key: vec![key],
        rows,
    }
}

/// Resolve `names` to attribute ids.
fn attr_ids(ctx: &PlanContext<'_>, names: &[String]) -> Result<Vec<AttrId>> {
    names
        .iter()
        .map(|n| {
            ctx.schema
                .get_by_name(n)
                .map(|e| e.id)
                .ok_or_else(|| TreeError::InvalidQuery(format!("unknown attribute '{n}'")))
        })
        .collect()
}

/// The attributes to read for a query: the key columns, then any aggregate attributes not
/// already among them, with the position of each aggregate attribute in the result.
fn read_plan(key_ids: &[AttrId], agg: &AggPlan) -> (Vec<AttrId>, Vec<usize>) {
    let mut read = key_ids.to_vec();
    let positions = agg
        .attrs
        .iter()
        .map(|a| match read.iter().position(|r| r == a) {
            Some(p) => p,
            None => {
                read.push(*a);
                read.len() - 1
            }
        })
        .collect();
    (read, positions)
}

fn dict_missing_error() -> TreeError {
    TreeError::CorruptedData("dictionary-encoded ColumnBlock requires a ColumnDict".into())
}

fn dict_code_error(code: u32, dict: &ColumnDict) -> TreeError {
    TreeError::CorruptedData(format!(
        "ColumnBlock dictionary code {code} out of range for dictionary of {} entries",
        dict.len()
    ))
}

fn extract_key_input<'a>(
    view: Option<ColumnBlockView<'a>>,
    slot: u8,
    attr_type: AttributeType,
    dict: Option<&'a ColumnDict>,
) -> Result<KeyInput<'a>> {
    let Some(view) = view else {
        return Ok(KeyInput::Null);
    };
    if !view.is_present(slot) {
        return Ok(KeyInput::Null);
    }
    Ok(match attr_type {
        AttributeType::Bool => KeyInput::Bool(view.get_bool(slot).unwrap()),
        AttributeType::Int => KeyInput::Int(view.get_i64(slot).unwrap()),
        AttributeType::Uint => KeyInput::Uint(view.get_u64(slot).unwrap()),
        AttributeType::Float => KeyInput::Float(view.get_f64(slot).unwrap()),
        AttributeType::String => {
            if view.is_fsst() {
                // Pure FSST chunks use chunk-local compressed grouping; mixed chunks
                // fall back to the scalar reader before reaching this helper.
                return Err(TreeError::CorruptedData(
                    "FSST-encoded group key reached the generic key extractor".into(),
                ));
            } else if view.is_dict() {
                let dict = dict.ok_or_else(dict_missing_error)?;
                let codes = view.dict_codes().ok_or_else(|| {
                    TreeError::CorruptedData(
                        "dictionary-encoded ColumnBlock present slot missing code".into(),
                    )
                })?;
                let code = codes
                    .code_at(slot)
                    .ok_or_else(|| {
                        TreeError::CorruptedData(
                            "dictionary-encoded ColumnBlock present slot missing code".into(),
                        )
                    })?;
                let s = dict.get_str(code).ok_or_else(|| dict_code_error(code, dict))?;
                KeyInput::Str(s)
            } else {
                let bytes = view.get_str(slot).expect("present string slot has bytes");
                let s = std::str::from_utf8(bytes).map_err(|e| {
                    TreeError::CorruptedData(format!("column string utf8: {e}"))
                })?;
                KeyInput::Str(s)
            }
        }
        other => {
            return Err(TreeError::InvariantViolation(format!(
                "group key attribute has unsupported type {other:?}"
            )));
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn merge_chunk_acc(
    plan: &AggPlan,
    plan_dicts: &[Option<&ColumnDict>],
    plan_fssts: &[Option<&ColumnFsstTable>],
    key: Vec<ScalarValue>,
    id: GroupKeyId,
    acc: ChunkAcc,
    index: &mut FastHashMap<GroupKeyId, usize>,
    groups: &mut Vec<(Vec<ScalarValue>, GroupAcc)>,
) -> Result<()> {
    let slot = if let Some(&slot) = index.get(&id) {
        slot
    } else {
        let slot = groups.len();
        groups.push((key, GroupAcc::new(plan)));
        index.insert(id, slot);
        slot
    };
    let other = acc.into_group_acc(plan, plan_dicts, plan_fssts)?;
    groups[slot].1.merge(plan, &other);
    Ok(())
}

/// Fold one row batch through the generic `ScalarValue` column reader (open segments or
/// attributes that are not columnar).
#[allow(clippy::too_many_arguments)]
fn fold_scalar_chunk(
    reader: &ColumnReader<'_>,
    read: &[AttrId],
    nkeys: usize,
    positions: &[usize],
    plan: &AggPlan,
    null_policy: GroupNullPolicy,
    encoder: &mut KeyEncoder,
    index: &mut FastHashMap<GroupKeyId, usize>,
    groups: &mut Vec<(Vec<ScalarValue>, GroupAcc)>,
    chunk: &[RowId],
) -> Result<()> {
    let cols = read_columns(reader, read, chunk)?;
    let mut values: Vec<Option<&ScalarValue>> = Vec::with_capacity(positions.len());
    for i in 0..chunk.len() {
        if null_policy == GroupNullPolicy::Exclude
            && cols[..nkeys].iter().any(|c| c[i].is_none())
        {
            continue;
        }
        let id = encoder.encode_with(nkeys, |c| cols[c][i].as_ref());
        let slot = if let Some(&slot) = index.get(&id) {
            slot
        } else {
            let slot = groups.len();
            groups.push((key_at(&cols[..nkeys], i), GroupAcc::new(plan)));
            index.insert(id, slot);
            slot
        };
        values.clear();
        values.extend(positions.iter().map(|&p| cols[p][i].as_ref()));
        groups[slot].1.add(plan, &values);
    }
    Ok(())
}

/// Fold every row of `rows` into per-group accumulators.
#[allow(clippy::needless_range_loop)]
fn hash_aggregate(
    ctx: &PlanContext<'_>,
    spec: &GroupAggregateSpec,
    rows: &RowSet,
) -> Result<Vec<FinishedGroup>> {
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let key_ids = attr_ids(ctx, &spec.attrs)?;
    let plan = AggPlan::new(ctx.schema, &spec.aggregates)?;
    let (read, positions) = read_plan(&key_ids, &plan);
    let nkeys = key_ids.len();
    let read_types: Vec<AttributeType> = read
        .iter()
        .map(|&attr| {
            ctx.schema
                .get_by_id(attr)
                .map(|e| e.attr_type)
                .ok_or_else(|| TreeError::InvariantViolation(format!("unknown attr {attr}")))
        })
        .collect::<Result<_>>()?;
    let plan_needs_value: Vec<bool> = (0..plan.attrs.len())
        .map(|p| {
            plan.specs
                .iter()
                .zip(&plan.slots)
                .any(|(spec, slot)| {
                    *slot == Some(p)
                        && !matches!(spec.kind, AggregateKind::CountPresent(_))
                })
        })
        .collect();
    let key_is_dict_string = ctx
        .schema
        .get_by_id(key_ids[0])
        .is_some_and(|e| e.dictionary && e.attr_type == AttributeType::String);
    let key_is_fsst_string = ctx
        .schema
        .get_by_id(key_ids[0])
        .is_some_and(|e| e.fsst && e.attr_type == AttributeType::String);
    let reader = ColumnReader::new(ctx);
    let mut encoder = KeyEncoder::new(ctx.schema, &spec.attrs)?;
    let mut index: FastHashMap<GroupKeyId, usize> = FastHashMap::default();
    let mut groups: Vec<(Vec<ScalarValue>, GroupAcc)> = Vec::new();

    for_each_row_chunk(rows, |chunk| {
        if chunk.is_empty() {
            return Ok(());
        }
        let seg = chunk[0].seg();
        let all_columnar = read
            .iter()
            .all(|&attr| reader.segment_has_columns(seg, attr));
        if !all_columnar {
            return fold_scalar_chunk(
                &reader,
                &read,
                nkeys,
                &positions,
                &plan,
                spec.null_policy,
                &mut encoder,
                &mut index,
                &mut groups,
                chunk,
            );
        }

        let mut loaded = Vec::with_capacity(read.len());
        for &attr in &read {
            let (mut chunks, fallback) = reader.load_column_chunks(attr, chunk)?;
            if chunks.len() != 1 || !fallback.is_empty() {
                return fold_scalar_chunk(
                    &reader,
                    &read,
                    nkeys,
                    &positions,
                    &plan,
                    spec.null_policy,
                    &mut encoder,
                    &mut index,
                    &mut groups,
                    chunk,
                );
            }
            loaded.push(chunks.pop().unwrap());
        }
        let mut views = Vec::with_capacity(loaded.len());
        for chunk_data in &loaded {
            views.push(chunk_data.views()?);
        }
        let dicts: Vec<Option<&ColumnDict>> =
            loaded.iter().map(|chunk_data| chunk_data.dict()).collect();
        let plan_dicts: Vec<Option<&ColumnDict>> =
            positions.iter().map(|&r| dicts[r]).collect();
        let fssts: Vec<Option<&ColumnFsstTable>> =
            loaded.iter().map(|chunk_data| chunk_data.fsst()).collect();
        let plan_fssts: Vec<Option<&ColumnFsstTable>> =
            positions.iter().map(|&r| fssts[r]).collect();
        let block_count = loaded[0].block_count();
        let single_dict_key = nkeys == 1
            && key_is_dict_string
            && views[0]
                .iter()
                .all(|view| view.as_ref().is_none_or(|v| v.is_dict()));

        let single_fixed_key = nkeys == 1
            && matches!(
                read_types[0],
                AttributeType::Int | AttributeType::Uint | AttributeType::Bool
            );
        let mut key_inputs: Vec<KeyInput<'_>> = Vec::with_capacity(nkeys);
        let mut plan_blocks: Vec<PlanAttrBlock<'_>> = Vec::with_capacity(plan.attrs.len());

        if single_dict_key {
            let dict = loaded[0].dict();
            let dict_len = dict.map_or(0, ColumnDict::len);
            let use_dense = dict.is_some_and(|d| {
                d.len() <= 4096 || chunk.len().saturating_mul(4) >= d.len()
            });
            let mut dense: Vec<Option<ChunkAcc>> = Vec::new();
            if use_dense {
                dense.resize_with(dict_len, || None);
            }
            let mut sparse: FastHashMap<u32, ChunkAcc> = FastHashMap::default();
            let mut null_acc: Option<ChunkAcc> = None;

            for bi in 0..block_count {
                let row_range = loaded[0].row_range(bi);
                plan_blocks.clear();
                for (p, &read_i) in positions.iter().enumerate() {
                    plan_blocks.push(PlanAttrBlock::new(
                        views[read_i][bi],
                        read_types[read_i],
                        plan_needs_value[p],
                        dicts[read_i],
                        fssts[read_i],
                    ));
                }
                let key_view = views[0][bi];
                let key_codes = key_view.and_then(|v| v.dict_codes());
                for ri in row_range {
                    let slot = chunk[ri].slot();
                    let present = key_view.is_some_and(|v| v.is_present(slot));
                    if !present {
                        if spec.null_policy == GroupNullPolicy::Exclude {
                            continue;
                        }
                        let acc = null_acc.get_or_insert_with(|| ChunkAcc::new(&plan));
                        acc.add_row(&plan, &plan_blocks, slot)?;
                        continue;
                    }
                    let dict = dict.ok_or_else(dict_missing_error)?;
                    let code = key_codes
                        .and_then(|codes| codes.code_at(slot))
                        .ok_or_else(|| {
                            TreeError::CorruptedData(
                                "dictionary-encoded ColumnBlock present slot missing code"
                                    .into(),
                            )
                        })?;
                    if code as usize >= dict_len {
                        return Err(dict_code_error(code, dict));
                    }
                    let acc = if use_dense {
                        let slot_acc = &mut dense[code as usize];
                        if slot_acc.is_none() {
                            *slot_acc = Some(ChunkAcc::new(&plan));
                        }
                        slot_acc.as_mut().unwrap()
                    } else {
                        sparse
                            .entry(code)
                            .or_insert_with(|| ChunkAcc::new(&plan))
                    };
                    acc.add_row(&plan, &plan_blocks, slot)?;
                }
            }

            if !sparse.is_empty() || dense.iter().any(Option::is_some) {
                let dict = dict.ok_or_else(dict_missing_error)?;
                if use_dense {
                    for (code, slot_acc) in dense.into_iter().enumerate() {
                        let Some(acc) = slot_acc else {
                            continue;
                        };
                        let code = code as u32;
                        let s = dict.get_str(code).ok_or_else(|| dict_code_error(code, dict))?;
                        let key_str = s.to_owned();
                        let id = encoder.encode_single_string(&key_str);
                        merge_chunk_acc(
                            &plan,
                            &plan_dicts,
                            &plan_fssts,
                            vec![ScalarValue::String(key_str)],
                            id,
                            acc,
                            &mut index,
                            &mut groups,
                        )?;
                    }
                } else {
                    for (code, acc) in sparse {
                        let s = dict.get_str(code).ok_or_else(|| dict_code_error(code, dict))?;
                        let key_str = s.to_owned();
                        let id = encoder.encode_single_string(&key_str);
                        merge_chunk_acc(
                            &plan,
                            &plan_dicts,
                            &plan_fssts,
                            vec![ScalarValue::String(key_str)],
                            id,
                            acc,
                            &mut index,
                            &mut groups,
                        )?;
                    }
                }
            }
            if let Some(acc) = null_acc {
                let id = encoder.encode_single_null();
                merge_chunk_acc(
                    &plan,
                    &plan_dicts,
                    &plan_fssts,
                    vec![ScalarValue::Null],
                    id,
                    acc,
                    &mut index,
                    &mut groups,
                )?;
            }
            return Ok(());
        }

        let mut chunk_accs: Vec<Option<ChunkAcc>> = Vec::new();
        let mut touched: Vec<usize> = Vec::new();
        if single_fixed_key {
            let ty = read_types[0];
            for bi in 0..block_count {
                let row_range = loaded[0].row_range(bi);
                plan_blocks.clear();
                for (p, &read_i) in positions.iter().enumerate() {
                    plan_blocks.push(PlanAttrBlock::new(
                        views[read_i][bi],
                        read_types[read_i],
                        plan_needs_value[p],
                        dicts[read_i],
                        fssts[read_i],
                    ));
                }
                let key_view = views[0][bi];
                for ri in row_range {
                    let slot = chunk[ri].slot();
                    let present = key_view.is_some_and(|v| v.is_present(slot));
                    let id = if !present {
                        if spec.null_policy == GroupNullPolicy::Exclude {
                            continue;
                        }
                        GroupKeyId::Fixed(None)
                    } else {
                        let key_view = key_view.unwrap();
                        let value = match ty {
                            AttributeType::Int => {
                                (key_view.get_i64(slot).unwrap() as u64) ^ (1 << 63)
                            }
                            AttributeType::Uint => key_view.get_u64(slot).unwrap(),
                            AttributeType::Bool => u64::from(key_view.get_bool(slot).unwrap()),
                            _ => unreachable!(),
                        };
                        GroupKeyId::Fixed(Some(value))
                    };
                    let group_slot = if let Some(&slot) = index.get(&id) {
                        slot
                    } else {
                        let scalar = match id {
                            GroupKeyId::Fixed(None) => ScalarValue::Null,
                            GroupKeyId::Fixed(Some(v)) => match ty {
                                AttributeType::Int => ScalarValue::Int((v ^ (1 << 63)) as i64),
                                AttributeType::Uint => ScalarValue::Uint(v),
                                AttributeType::Bool => ScalarValue::Bool(v != 0),
                                _ => unreachable!(),
                            },
                            _ => unreachable!(),
                        };
                        let slot = groups.len();
                        groups.push((vec![scalar], GroupAcc::new(&plan)));
                        index.insert(id, slot);
                        slot
                    };
                    if chunk_accs.len() < groups.len() {
                        chunk_accs.resize_with(groups.len(), || None);
                    }
                    if chunk_accs[group_slot].is_none() {
                        chunk_accs[group_slot] = Some(ChunkAcc::new(&plan));
                        touched.push(group_slot);
                    }
                    let acc = chunk_accs[group_slot].as_mut().unwrap();
                    acc.add_row(&plan, &plan_blocks, slot)?;
                }
            }
            for group_slot in touched {
                if let Some(acc) = chunk_accs[group_slot].take() {
                    let other = acc.into_group_acc(&plan, &plan_dicts, &plan_fssts)?;
                    groups[group_slot].1.merge(&plan, &other);
                }
            }
            return Ok(());
        }

        // Single FSST string key over a pure FSST chunk: group on the compressed
        // byte slices (a bijection under the chunk table) and decompress each
        // distinct key once when merging into the global group map.
        let single_fsst_key = nkeys == 1
            && key_is_fsst_string
            && loaded[0].fsst().is_some()
            && views[0]
                .iter()
                .all(|view| view.as_ref().is_none_or(|v| v.is_fsst()));
        if single_fsst_key {
            let table = loaded[0]
                .fsst()
                .expect("single_fsst_key requires a chunk FSST table");
            let mut sparse: FastHashMap<&[u8], ChunkAcc> = FastHashMap::default();
            let mut null_acc: Option<ChunkAcc> = None;
            for bi in 0..block_count {
                let row_range = loaded[0].row_range(bi);
                plan_blocks.clear();
                for (p, &read_i) in positions.iter().enumerate() {
                    plan_blocks.push(PlanAttrBlock::new(
                        views[read_i][bi],
                        read_types[read_i],
                        plan_needs_value[p],
                        dicts[read_i],
                        fssts[read_i],
                    ));
                }
                let key_view = views[0][bi];
                for ri in row_range {
                    let slot = chunk[ri].slot();
                    let present = key_view.is_some_and(|v| v.is_present(slot));
                    if !present {
                        if spec.null_policy == GroupNullPolicy::Exclude {
                            continue;
                        }
                        let acc = null_acc.get_or_insert_with(|| ChunkAcc::new(&plan));
                        acc.add_row(&plan, &plan_blocks, slot)?;
                        continue;
                    }
                    let comp = key_view
                        .and_then(|v| v.fsst_bytes_at(slot))
                        .ok_or_else(|| {
                            TreeError::CorruptedData(
                                "FSST-encoded ColumnBlock present slot missing bytes".into(),
                            )
                        })?;
                    let acc = sparse
                        .entry(comp)
                        .or_insert_with(|| ChunkAcc::new(&plan));
                    acc.add_row(&plan, &plan_blocks, slot)?;
                }
            }
            let mut scratch = Vec::new();
            for (comp, acc) in sparse {
                let key_str = table.decompress_into(comp, &mut scratch)?.to_owned();
                let id = encoder.encode_single_string(&key_str);
                merge_chunk_acc(
                    &plan,
                    &plan_dicts,
                    &plan_fssts,
                    vec![ScalarValue::String(key_str)],
                    id,
                    acc,
                    &mut index,
                    &mut groups,
                )?;
            }
            if let Some(acc) = null_acc {
                let id = encoder.encode_single_null();
                merge_chunk_acc(
                    &plan,
                    &plan_dicts,
                    &plan_fssts,
                    vec![ScalarValue::Null],
                    id,
                    acc,
                    &mut index,
                    &mut groups,
                )?;
            }
            return Ok(());
        }

        // Any remaining FSST key block (mixed raw/FSST chunk or composite keys) goes
        // through the scalar column reader, which decodes FSST slots correctly.
        if (0..nkeys).any(|ki| {
            views[ki]
                .iter()
                .any(|v| v.as_ref().is_some_and(|v| v.is_fsst()))
        }) {
            return fold_scalar_chunk(
                &reader,
                &read,
                nkeys,
                &positions,
                &plan,
                spec.null_policy,
                &mut encoder,
                &mut index,
                &mut groups,
                chunk,
            );
        }

        for bi in 0..block_count {
            let row_range = loaded[0].row_range(bi);
            plan_blocks.clear();
            for (p, &read_i) in positions.iter().enumerate() {
                plan_blocks.push(PlanAttrBlock::new(
                    views[read_i][bi],
                    read_types[read_i],
                    plan_needs_value[p],
                    dicts[read_i],
                    fssts[read_i],
                ));
            }
            for ri in row_range {
                let slot = chunk[ri].slot();
                key_inputs.clear();
                let mut null_key = false;
                for ki in 0..nkeys {
                    let input =
                        extract_key_input(views[ki][bi], slot, read_types[ki], dicts[ki])?;
                    if matches!(input, KeyInput::Null) {
                        null_key = true;
                    }
                    key_inputs.push(input);
                }
                if null_key && spec.null_policy == GroupNullPolicy::Exclude {
                    continue;
                }
                let id = encoder.encode_inputs(&key_inputs);
                let group_slot = if let Some(&slot) = index.get(&id) {
                    slot
                } else {
                    let key: Vec<ScalarValue> =
                        key_inputs.iter().map(|input| input.into_scalar()).collect();
                    let slot = groups.len();
                    groups.push((key, GroupAcc::new(&plan)));
                    index.insert(id, slot);
                    slot
                };
                if chunk_accs.len() < groups.len() {
                    chunk_accs.resize_with(groups.len(), || None);
                }
                if chunk_accs[group_slot].is_none() {
                    chunk_accs[group_slot] = Some(ChunkAcc::new(&plan));
                    touched.push(group_slot);
                }
                let acc = chunk_accs[group_slot].as_mut().unwrap();
                acc.add_row(&plan, &plan_blocks, slot)?;
            }
        }
        for group_slot in touched {
            if let Some(acc) = chunk_accs[group_slot].take() {
                let other = acc.into_group_acc(&plan, &plan_dicts, &plan_fssts)?;
                groups[group_slot].1.merge(&plan, &other);
            }
        }
        Ok(())
    })?;

    Ok(groups
        .into_iter()
        .map(|(key, acc)| FinishedGroup {
            key,
            rows: acc.rows(),
            aggregates: acc.finish(&plan),
        })
        .collect())
}

// -------------------------------------------------------------------------------------------
// Aggregations attached to grouped searches
// -------------------------------------------------------------------------------------------

/// The documents a grouped search's aggregations cover under
/// [`AggregateScope::MatchedPopulation`].
///
/// ```text
/// // query_grouped(rank_by, Some(&tenant_7), spec)
/// MatchedPopulation { filter: Some(tenant = 7), rank: Some(|| rows with score > 0) }
/// ```
pub(crate) struct MatchedPopulation<'a> {
    /// The query's filter; every live row when `None`.
    pub filter: Option<&'a FilterQuery>,
    /// Computes the rows the query's rank expression matches, for lexical queries. It runs
    /// only when the aggregations need it.
    pub rank: Option<&'a dyn Fn() -> Result<RowSet>>,
}

/// Aggregate values of each group, aligned with `groups`.
///
/// `GroupHits` aggregates the returned hits; `MatchedPopulation` aggregates every document of
/// the group that matches the query. Singleton null groups hold one document, so both scopes
/// agree for them.
pub(crate) fn attach_aggregates<H>(
    ctx: &PlanContext<'_>,
    spec: &GroupBySpec,
    groups: &[CollectedGroup<H>],
    population: &MatchedPopulation<'_>,
    stats: &mut ExecStats,
) -> Result<Vec<BTreeMap<String, AggregateValue>>> {
    if spec.aggregates.is_empty() || groups.is_empty() {
        return Ok(vec![BTreeMap::new(); groups.len()]);
    }
    let plan = AggPlan::new(ctx.schema, &spec.aggregates)?;
    let reader = ColumnReader::new(ctx);
    let hits_only = |subset: &[&CollectedGroup<H>]| aggregate_hits(&reader, &plan, subset);

    if spec.aggregate_scope == AggregateScope::GroupHits {
        let all: Vec<&CollectedGroup<H>> = groups.iter().collect();
        return hits_only(&all);
    }

    let mut out: Vec<Option<BTreeMap<String, AggregateValue>>> = vec![None; groups.len()];
    let singletons: Vec<usize> = (0..groups.len()).filter(|&i| groups[i].singleton).collect();
    let singleton_groups: Vec<&CollectedGroup<H>> =
        singletons.iter().map(|&i| &groups[i]).collect();
    for (&i, aggs) in singletons.iter().zip(hits_only(&singleton_groups)?) {
        out[i] = Some(aggs);
    }

    let regular: Vec<usize> = (0..groups.len())
        .filter(|&i| !groups[i].singleton)
        .collect();
    if !regular.is_empty() {
        let key_ids = attr_ids(ctx, &spec.attrs)?;
        let mut rows = matched_rows(ctx, spec, groups, &regular, population, stats)?;
        if let Some(rank) = population.rank {
            rows = rows.and(&rank()?);
        }
        let (read, positions) = read_plan(&key_ids, &plan);
        let nkeys = key_ids.len();
        let mut encoder = KeyEncoder::new(ctx.schema, &spec.attrs)?;
        let mut slot_of: HashMap<&GroupKeyId, usize> = HashMap::with_capacity(regular.len());
        for (pos, &i) in regular.iter().enumerate() {
            slot_of.insert(&groups[i].id, pos);
        }
        let mut accs: Vec<GroupAcc> = regular.iter().map(|_| GroupAcc::new(&plan)).collect();
        for_each_chunk(&rows, |chunk| {
            let cols = read_columns(&reader, &read, chunk)?;
            let mut values: Vec<Option<&ScalarValue>> = Vec::with_capacity(positions.len());
            for (i, _) in chunk.iter().enumerate() {
                let id = encoder.encode_with(nkeys, |c| cols[c][i].as_ref());
                let Some(&pos) = slot_of.get(&id) else {
                    continue;
                };
                values.clear();
                values.extend(positions.iter().map(|&p| cols[p][i].as_ref()));
                accs[pos].add(&plan, &values);
            }
            Ok(())
        })?;
        for (&i, acc) in regular.iter().zip(accs) {
            out[i] = Some(acc.finish(&plan));
        }
    }
    Ok(out.into_iter().map(Option::unwrap_or_default).collect())
}

/// Aggregate the hits of each group in `groups`.
fn aggregate_hits<H>(
    reader: &ColumnReader<'_>,
    plan: &AggPlan,
    groups: &[&CollectedGroup<H>],
) -> Result<Vec<BTreeMap<String, AggregateValue>>> {
    let rows: Vec<RowId> = groups.iter().flat_map(|g| g.rows.iter().copied()).collect();
    let cols = read_columns_any_order(reader, &plan.attrs, &rows)?;
    let mut at = 0;
    let mut values: Vec<Option<&ScalarValue>> = Vec::with_capacity(plan.attrs.len());
    Ok(groups
        .iter()
        .map(|g| {
            let mut acc = GroupAcc::new(plan);
            for _ in &g.rows {
                values.clear();
                values.extend(cols.iter().map(|c| c[at].as_ref()));
                acc.add(plan, &values);
                at += 1;
            }
            acc.finish(plan)
        })
        .collect())
}

/// The rows the aggregations of the `regular` groups may need: the query's filter matches,
/// narrowed to the winning keys when every key attribute is filterable.
fn matched_rows<H>(
    ctx: &PlanContext<'_>,
    spec: &GroupBySpec,
    groups: &[CollectedGroup<H>],
    regular: &[usize],
    population: &MatchedPopulation<'_>,
    stats: &mut ExecStats,
) -> Result<RowSet> {
    let filterable = spec
        .attrs
        .iter()
        .all(|a| ctx.schema.get_by_name(a).is_some_and(|e| e.filterable));
    let narrow = filterable && (spec.attrs.len() == 1 || regular.len() <= MAX_KEY_FILTER_GROUPS);
    if narrow {
        let keys: Vec<&[ScalarValue]> = regular.iter().map(|&i| groups[i].key.as_slice()).collect();
        let key_filter = winning_key_filter(&spec.attrs, &keys);
        let combined = match population.filter {
            Some(f) => Filter::And(vec![f.filter().clone(), key_filter]),
            None => key_filter,
        };
        return materialize_filter(ctx, &combined);
    }
    Ok(match population.filter {
        Some(f) => materialize(ctx, f.execute(ctx, stats)?)?.into_owned(),
        None => RowSet::from_all_live(&*ctx.snap),
    })
}

/// A filter matching exactly the documents whose key is one of `keys`.
fn winning_key_filter(attrs: &[String], keys: &[&[ScalarValue]]) -> Filter {
    if let [attr] = attrs {
        let mut branches = Vec::new();
        let values: Vec<ScalarValue> = keys
            .iter()
            .filter(|k| !is_null_keyed(k))
            .map(|k| k[0].clone())
            .collect();
        if !values.is_empty() {
            branches.push(Filter::In(attr.clone(), values));
        }
        if keys.iter().any(|k| is_null_keyed(k)) {
            branches.push(Filter::IsNull(attr.clone()));
        }
        return one_of(Filter::Or, branches);
    }
    let branches = keys
        .iter()
        .map(|key| {
            let terms = attrs
                .iter()
                .zip(key.iter())
                .map(|(attr, value)| match value {
                    ScalarValue::Null => Filter::IsNull(attr.clone()),
                    v => Filter::Eq(attr.clone(), v.clone()),
                })
                .collect();
            one_of(Filter::And, terms)
        })
        .collect();
    one_of(Filter::Or, branches)
}

/// `combine(children)`, or the lone child.
fn one_of(combine: fn(Vec<Filter>) -> Filter, mut children: Vec<Filter>) -> Filter {
    if children.len() == 1 {
        children.remove(0)
    } else {
        combine(children)
    }
}
