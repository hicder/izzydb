//! Per-group aggregate accumulators and group ordering.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use izzydb_core::config::AttrId;
use izzydb_core::error::{Result, TreeError};
use izzydb_core::facet::cmp_scalar_value;
use izzydb_core::group_by::{
    AggregateKind, AggregateSpec, AggregateValue, GroupSort, cmp_aggregate_value,
};
use izzydb_core::schema::{CollectionSchema, ScalarValue};

use super::key::canonical_value;

/// The aggregations of one query compiled against the schema.
///
/// Attributes shared by several aggregations are read once: `attrs` lists each distinct
/// attribute and `slots` maps every aggregation to its column.
///
/// ```text
/// // [Count, Avg("price"), Max("price"), Min("name")]
/// AggPlan { attrs: [price_id, name_id], slots: [None, Some(0), Some(0), Some(1)] }
/// ```
pub(crate) struct AggPlan {
    /// The requested aggregations, in output order.
    pub specs: Vec<AggregateSpec>,
    /// Distinct attributes the aggregations read.
    pub attrs: Vec<AttrId>,
    /// For each aggregation, the index into `attrs` of the attribute it reads.
    pub slots: Vec<Option<usize>>,
}

impl AggPlan {
    /// Compile `specs` against `schema`. The specs must already be validated.
    pub(crate) fn new(schema: &CollectionSchema, specs: &[AggregateSpec]) -> Result<Self> {
        let mut attrs: Vec<AttrId> = Vec::new();
        let mut slots = Vec::with_capacity(specs.len());
        for spec in specs {
            let slot = match spec.kind.attr() {
                None => None,
                Some(name) => {
                    let id = schema
                        .get_by_name(name)
                        .ok_or_else(|| {
                            TreeError::InvalidQuery(format!("unknown aggregate attribute '{name}'"))
                        })?
                        .id;
                    Some(match attrs.iter().position(|&a| a == id) {
                        Some(i) => i,
                        None => {
                            attrs.push(id);
                            attrs.len() - 1
                        }
                    })
                }
            };
            slots.push(slot);
        }
        Ok(Self {
            specs: specs.to_vec(),
            attrs,
            slots,
        })
    }
}

/// Running state of one aggregation in one group.
///
/// ```text
/// AccState::Avg { sum: 25.0, n: 2 }
/// ```
#[derive(Debug, Clone)]
enum AccState {
    /// `COUNT(*)`.
    Count(u64),
    /// `COUNT(attr)`.
    CountPresent(u64),
    /// `SUM(attr)`.
    Sum(f64),
    /// `AVG(attr)`: running sum and number of values.
    Avg { sum: f64, n: u64 },
    /// `MIN(attr)`.
    Min(Option<ScalarValue>),
    /// `MAX(attr)`.
    Max(Option<ScalarValue>),
}

/// Running aggregates of one group.
///
/// ```text
/// let mut acc = GroupAcc::new(&plan);
/// acc.add(&plan, &[Some(ScalarValue::Float(9.5)), None]);   // one row
/// let values = acc.finish();                                // alias -> AggregateValue
/// ```
#[derive(Debug, Clone)]
pub(crate) struct GroupAcc {
    /// Rows added so far.
    rows: u64,
    /// One state per aggregation in the plan.
    states: Vec<AccState>,
}

fn as_f64(v: &ScalarValue) -> Option<f64> {
    match v {
        ScalarValue::Int(v) => Some(*v as f64),
        ScalarValue::Uint(v) => Some(*v as f64),
        ScalarValue::Float(v) => Some(*v),
        _ => None,
    }
}

impl GroupAcc {
    /// An empty accumulator for `plan`.
    pub(crate) fn new(plan: &AggPlan) -> Self {
        let states = plan
            .specs
            .iter()
            .map(|spec| match &spec.kind {
                AggregateKind::Count => AccState::Count(0),
                AggregateKind::CountPresent(_) => AccState::CountPresent(0),
                AggregateKind::Sum(_) => AccState::Sum(0.0),
                AggregateKind::Avg(_) => AccState::Avg { sum: 0.0, n: 0 },
                AggregateKind::Min(_) => AccState::Min(None),
                AggregateKind::Max(_) => AccState::Max(None),
            })
            .collect();
        Self { rows: 0, states }
    }

    /// Rows added so far.
    pub(crate) fn rows(&self) -> u64 {
        self.rows
    }

    /// Add one row. `values[i]` is the row's value of `plan.attrs[i]` (`None` for missing).
    pub(crate) fn add(&mut self, plan: &AggPlan, values: &[Option<&ScalarValue>]) {
        self.rows += 1;
        for (state, slot) in self.states.iter_mut().zip(&plan.slots) {
            let value = slot.and_then(|s| values[s]);
            match state {
                AccState::Count(n) => *n += 1,
                AccState::CountPresent(n) => *n += u64::from(value.is_some()),
                AccState::Sum(sum) => {
                    if let Some(v) = value.and_then(as_f64) {
                        *sum += v;
                    }
                }
                AccState::Avg { sum, n } => {
                    if let Some(v) = value.and_then(as_f64) {
                        *sum += v;
                        *n += 1;
                    }
                }
                AccState::Min(cur) => {
                    if let Some(v) = value
                        && cur
                            .as_ref()
                            .is_none_or(|c| cmp_scalar_value(v, c) == Ordering::Less)
                    {
                        *cur = Some(canonical_value(v.clone()));
                    }
                }
                AccState::Max(cur) => {
                    if let Some(v) = value
                        && cur
                            .as_ref()
                            .is_none_or(|c| cmp_scalar_value(v, c) == Ordering::Greater)
                    {
                        *cur = Some(canonical_value(v.clone()));
                    }
                }
            }
        }
    }

    /// The aggregate values keyed by alias.
    pub(crate) fn finish(self, plan: &AggPlan) -> BTreeMap<String, AggregateValue> {
        plan.specs
            .iter()
            .zip(self.states)
            .map(|(spec, state)| {
                let value = match state {
                    AccState::Count(n) | AccState::CountPresent(n) => AggregateValue::Count(n),
                    AccState::Sum(s) => AggregateValue::Sum(s),
                    AccState::Avg { sum, n } => {
                        AggregateValue::Avg((n > 0).then(|| sum / n as f64))
                    }
                    AccState::Min(v) => AggregateValue::Min(v),
                    AccState::Max(v) => AggregateValue::Max(v),
                };
                (spec.alias.clone(), value)
            })
            .collect()
    }
}

/// One group with its final aggregates, before sorting and truncation.
///
/// ```text
/// FinishedGroup { key: [String("acme")], rows: 120, aggregates: { "count": Count(120) } }
/// ```
#[derive(Debug, Clone)]
pub(crate) struct FinishedGroup {
    /// The group's key tuple.
    pub key: Vec<ScalarValue>,
    /// Matching rows in the group.
    pub rows: u64,
    /// Aggregate values keyed by alias.
    pub aggregates: BTreeMap<String, AggregateValue>,
}

fn cmp_keys(a: &[ScalarValue], b: &[ScalarValue]) -> Ordering {
    a.iter()
        .zip(b)
        .map(|(x, y)| cmp_scalar_value(x, y))
        .find(|o| *o != Ordering::Equal)
        .unwrap_or(Ordering::Equal)
}

/// Order `groups` by `sort`. Aggregate sorts break ties by ascending key.
pub(crate) fn sort_groups(groups: &mut [FinishedGroup], sort: &GroupSort) {
    let by_aggregate = |a: &FinishedGroup, b: &FinishedGroup, alias: &str| match (
        a.aggregates.get(alias),
        b.aggregates.get(alias),
    ) {
        (Some(x), Some(y)) => cmp_aggregate_value(x, y),
        _ => Ordering::Equal,
    };
    match sort {
        GroupSort::KeyAsc => groups.sort_by(|a, b| cmp_keys(&a.key, &b.key)),
        GroupSort::KeyDesc => groups.sort_by(|a, b| cmp_keys(&b.key, &a.key)),
        GroupSort::AggregateDesc(alias) => {
            groups.sort_by(|a, b| by_aggregate(b, a, alias).then_with(|| cmp_keys(&a.key, &b.key)))
        }
        GroupSort::AggregateAsc(alias) => {
            groups.sort_by(|a, b| by_aggregate(a, b, alias).then_with(|| cmp_keys(&a.key, &b.key)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use izzydb_core::config::{DistanceMetric, TreeConfig};
    use izzydb_core::schema::{AttributeType, CollectionConfig};

    fn schema() -> CollectionSchema {
        let config = CollectionConfig::new(TreeConfig {
            dim: 2,
            metric: DistanceMetric::L2Squared,
            min_internal_fanout: 2,
            max_internal_fanout: 6,
            min_leaf_size: 2,
            max_leaf_size: 8,
            insert_beam_width: 4,
            lire_neighbor_count: 4,
            enable_lire: true,
            centroid_drift_eps: 1e-4,
        })
        .with_attribute("price", AttributeType::Float, false)
        .with_attribute("name", AttributeType::String, false);
        CollectionSchema::from_config(&config).unwrap()
    }

    fn all_specs() -> Vec<AggregateSpec> {
        vec![
            AggregateSpec::count(),
            AggregateSpec::count_present("price"),
            AggregateSpec::sum("price"),
            AggregateSpec::avg("price"),
            AggregateSpec::min("price"),
            AggregateSpec::max("price"),
            AggregateSpec::min("name"),
        ]
    }

    #[test]
    fn shares_columns_between_aggregates() {
        let plan = AggPlan::new(&schema(), &all_specs()).unwrap();
        assert_eq!(plan.attrs.len(), 2);
        assert_eq!(
            plan.slots,
            vec![None, Some(0), Some(0), Some(0), Some(0), Some(0), Some(1)]
        );
    }

    #[test]
    fn accumulates_every_kind() {
        let plan = AggPlan::new(&schema(), &all_specs()).unwrap();
        let mut acc = GroupAcc::new(&plan);
        let (a, b, n1, n2) = (
            ScalarValue::Float(10.0),
            ScalarValue::Float(-0.0),
            ScalarValue::from("pear"),
            ScalarValue::from("apple"),
        );
        acc.add(&plan, &[Some(&a), Some(&n1)]);
        acc.add(&plan, &[None, Some(&n2)]);
        acc.add(&plan, &[Some(&b), None]);
        assert_eq!(acc.rows(), 3);
        let out = acc.finish(&plan);
        assert_eq!(out["count"], AggregateValue::Count(3));
        assert_eq!(out["count(price)"], AggregateValue::Count(2));
        assert_eq!(out["sum(price)"], AggregateValue::Sum(10.0));
        assert_eq!(out["avg(price)"], AggregateValue::Avg(Some(5.0)));
        assert_eq!(
            out["min(price)"],
            AggregateValue::Min(Some(ScalarValue::Float(0.0)))
        );
        assert_eq!(
            out["max(price)"],
            AggregateValue::Max(Some(ScalarValue::Float(10.0)))
        );
        assert_eq!(
            out["min(name)"],
            AggregateValue::Min(Some(ScalarValue::from("apple")))
        );
    }

    #[test]
    fn all_null_group_has_empty_aggregates() {
        let plan = AggPlan::new(&schema(), &all_specs()).unwrap();
        let mut acc = GroupAcc::new(&plan);
        acc.add(&plan, &[None, None]);
        let out = acc.finish(&plan);
        assert_eq!(out["count"], AggregateValue::Count(1));
        assert_eq!(out["count(price)"], AggregateValue::Count(0));
        assert_eq!(out["sum(price)"], AggregateValue::Sum(0.0));
        assert_eq!(out["avg(price)"], AggregateValue::Avg(None));
        assert_eq!(out["min(price)"], AggregateValue::Min(None));
        assert_eq!(out["max(price)"], AggregateValue::Max(None));
    }

    fn group(key: i64, count: u64) -> FinishedGroup {
        FinishedGroup {
            key: vec![ScalarValue::Int(key)],
            rows: count,
            aggregates: BTreeMap::from([("count".to_string(), AggregateValue::Count(count))]),
        }
    }

    #[test]
    fn sorts_by_key_and_aggregate() {
        let keys = |g: &[FinishedGroup]| -> Vec<i64> {
            g.iter()
                .map(|g| match g.key[0] {
                    ScalarValue::Int(v) => v,
                    _ => unreachable!(),
                })
                .collect()
        };
        let mut groups = vec![group(3, 5), group(1, 9), group(2, 5), group(4, 1)];
        sort_groups(&mut groups, &GroupSort::KeyAsc);
        assert_eq!(keys(&groups), [1, 2, 3, 4]);
        sort_groups(&mut groups, &GroupSort::KeyDesc);
        assert_eq!(keys(&groups), [4, 3, 2, 1]);
        sort_groups(&mut groups, &GroupSort::AggregateDesc("count".into()));
        assert_eq!(keys(&groups), [1, 2, 3, 4]);
        sort_groups(&mut groups, &GroupSort::AggregateAsc("count".into()));
        assert_eq!(keys(&groups), [4, 2, 3, 1]);
    }
}
