//! Normalized filter expressions.

use std::collections::BTreeMap;

use izzydb_core::error::Result;
use izzydb_core::filter::{Filter, FtsPredicateKind, TokenQuery};
use izzydb_core::schema::{CollectionSchema, ScalarValue};

/// Identifies one node of a [`FilterExpr`] tree, in pre-order. Keys the estimator memo and the
/// per-node counts in query traces.
pub(crate) type ExprId = u32;

/// One bound of a range predicate: the value and whether it is inclusive.
pub(crate) type Bound = Option<(ScalarValue, bool)>;

/// One node of a normalized filter.
///
/// Normalization folds constants (`In []`, comparisons with NaN), rewrites null equality into
/// null tests, and merges the bounds an `And` places on one attribute into a single range.
/// The planner works only on this form; residual evaluation uses `orig`.
///
/// ```text
/// And[Gte(price, 5), Lt(price, 10)]
///   -> FilterExpr { id: 0, kind: Range { attr: "price", lo: (5, true), hi: (10, false) }, .. }
/// ```
#[derive(Debug, Clone)]
pub(crate) struct FilterExpr {
    /// Position of the node in pre-order.
    pub id: ExprId,
    /// The source [`Filter`] this node is equivalent to, used when it becomes a residual.
    pub orig: Filter,
    /// What the node tests.
    pub kind: ExprKind,
}

/// The operation of a [`FilterExpr`] node.
#[derive(Debug, Clone)]
pub(crate) enum ExprKind {
    All,
    Empty,
    /// `Eq` or `Contains` against a non-null value.
    Eq {
        attr: String,
        val: ScalarValue,
    },
    /// `In` or `ContainsAny`; a null value also matches missing attributes.
    In {
        attr: String,
        vals: Vec<ScalarValue>,
    },
    IsNull {
        attr: String,
    },
    IsNotNull {
        attr: String,
    },
    Range {
        attr: String,
        lo: Bound,
        hi: Bound,
    },
    Fts {
        kind: FtsPredicateKind,
        attr: String,
        query: TokenQuery,
        last_as_prefix: bool,
    },
    And(Vec<FilterExpr>),
    Or(Vec<FilterExpr>),
    Not(Box<FilterExpr>),
}

impl FilterExpr {
    /// Whether this expression is the constant `kind`.
    fn is_all(&self) -> bool {
        matches!(self.kind, ExprKind::All)
    }

    fn is_empty(&self) -> bool {
        matches!(self.kind, ExprKind::Empty)
    }

    fn number(&mut self, next: &mut ExprId) {
        self.id = *next;
        *next += 1;
        match &mut self.kind {
            ExprKind::And(children) | ExprKind::Or(children) => {
                for child in children {
                    child.number(next);
                }
            }
            ExprKind::Not(child) => child.number(next),
            _ => {}
        }
    }
}

/// A query's filter, validated and compiled exactly once.
///
/// ```text
/// let logical = LogicalFilter::new(&schema, &Filter::Eq("tenant".into(), 7u64.into()))?;
/// assert_eq!(logical.nodes, 1);
/// ```
#[derive(Debug, Clone)]
pub(crate) struct LogicalFilter {
    /// The caller's filter.
    pub filter: Filter,
    /// Its normalized expression tree.
    pub root: FilterExpr,
    /// Number of nodes in `root`; every [`ExprId`] is below it.
    pub nodes: ExprId,
}

impl LogicalFilter {
    /// Validate `filter` against `schema` and compile it.
    pub(crate) fn new(schema: &CollectionSchema, filter: &Filter) -> Result<Self> {
        filter.validate(schema)?;
        let mut root = compile_expr(filter)?;
        let mut nodes = 0;
        root.number(&mut nodes);
        Ok(Self {
            filter: filter.clone(),
            root,
            nodes,
        })
    }
}

fn is_nan(val: &ScalarValue) -> bool {
    matches!(val, ScalarValue::Float(v) if v.is_nan())
}

fn compile_expr(filter: &Filter) -> Result<FilterExpr> {
    let node = |kind| FilterExpr {
        id: 0,
        orig: filter.clone(),
        kind,
    };
    if let Some((kind, attr, query, last_as_prefix)) = filter.as_fts_predicate() {
        return Ok(node(ExprKind::Fts {
            kind,
            attr: attr.to_string(),
            query: query.clone(),
            last_as_prefix,
        }));
    }
    let range = |attr: &str, val: &ScalarValue, lo: bool, incl: bool| {
        if is_nan(val) {
            return node(ExprKind::Empty);
        }
        let bound = Some((val.clone(), incl));
        node(ExprKind::Range {
            attr: attr.to_string(),
            lo: if lo { bound.clone() } else { None },
            hi: if lo { None } else { bound },
        })
    };
    let negate = |inner: Filter, kind: ExprKind| {
        node(ExprKind::Not(Box::new(FilterExpr {
            id: 0,
            orig: inner,
            kind,
        })))
    };
    Ok(match filter {
        Filter::Eq(attr, val) => {
            if is_nan(val) {
                node(ExprKind::Empty)
            } else if matches!(val, ScalarValue::Null) {
                node(ExprKind::IsNull { attr: attr.clone() })
            } else {
                node(ExprKind::Eq {
                    attr: attr.clone(),
                    val: val.clone(),
                })
            }
        }
        Filter::NotEq(attr, val) => {
            if is_nan(val) {
                node(ExprKind::All)
            } else if matches!(val, ScalarValue::Null) {
                node(ExprKind::IsNotNull { attr: attr.clone() })
            } else {
                negate(
                    Filter::Eq(attr.clone(), val.clone()),
                    ExprKind::Eq {
                        attr: attr.clone(),
                        val: val.clone(),
                    },
                )
            }
        }
        Filter::In(attr, vals) => {
            if vals.is_empty() {
                node(ExprKind::Empty)
            } else {
                node(ExprKind::In {
                    attr: attr.clone(),
                    vals: vals.clone(),
                })
            }
        }
        Filter::NotIn(attr, vals) => {
            if vals.is_empty() {
                node(ExprKind::All)
            } else {
                negate(
                    Filter::In(attr.clone(), vals.clone()),
                    ExprKind::In {
                        attr: attr.clone(),
                        vals: vals.clone(),
                    },
                )
            }
        }
        Filter::Contains(attr, val) => {
            if is_nan(val) {
                node(ExprKind::Empty)
            } else {
                node(ExprKind::Eq {
                    attr: attr.clone(),
                    val: val.clone(),
                })
            }
        }
        Filter::ContainsAny(attr, vals) => {
            if vals.is_empty() {
                node(ExprKind::Empty)
            } else {
                node(ExprKind::In {
                    attr: attr.clone(),
                    vals: vals.clone(),
                })
            }
        }
        Filter::IsNull(attr) => node(ExprKind::IsNull { attr: attr.clone() }),
        Filter::IsNotNull(attr) => node(ExprKind::IsNotNull { attr: attr.clone() }),
        Filter::Gt(attr, val) => range(attr, val, true, false),
        Filter::Gte(attr, val) => range(attr, val, true, true),
        Filter::Lt(attr, val) => range(attr, val, false, false),
        Filter::Lte(attr, val) => range(attr, val, false, true),
        Filter::And(children) => {
            let mut compiled = Vec::new();
            type Ranges = BTreeMap<String, (Bound, Bound, Vec<Filter>)>;
            let mut ranges_by_attr: Ranges = BTreeMap::new();
            for child in children {
                let c = compile_expr(child)?;
                if c.is_empty() {
                    return Ok(node(ExprKind::Empty));
                }
                if c.is_all() {
                    continue;
                }
                match c.kind {
                    ExprKind::Range { attr, lo, hi } => {
                        let entry = ranges_by_attr.entry(attr).or_default();
                        if let Some((new_lo, new_incl)) = lo {
                            entry.0 = Some(tighten_lo(entry.0.take(), new_lo, new_incl));
                        }
                        if let Some((new_hi, new_incl)) = hi {
                            entry.1 = Some(tighten_hi(entry.1.take(), new_hi, new_incl));
                        }
                        entry.2.push(c.orig);
                    }
                    kind => compiled.push(FilterExpr {
                        id: 0,
                        orig: c.orig,
                        kind,
                    }),
                }
            }
            for (attr, (lo, hi, mut origs)) in ranges_by_attr {
                let orig = if origs.len() == 1 {
                    origs.remove(0)
                } else {
                    Filter::And(origs)
                };
                compiled.push(FilterExpr {
                    id: 0,
                    orig,
                    kind: ExprKind::Range { attr, lo, hi },
                });
            }
            match compiled.len() {
                0 => node(ExprKind::All),
                1 => compiled.remove(0),
                _ => node(ExprKind::And(compiled)),
            }
        }
        Filter::Or(children) => {
            let mut compiled = Vec::new();
            for child in children {
                let c = compile_expr(child)?;
                if c.is_all() {
                    return Ok(node(ExprKind::All));
                }
                if !c.is_empty() {
                    compiled.push(c);
                }
            }
            match compiled.len() {
                0 => node(ExprKind::Empty),
                1 => compiled.remove(0),
                _ => node(ExprKind::Or(compiled)),
            }
        }
        Filter::Not(child) => {
            let c = compile_expr(child)?;
            if c.is_all() {
                node(ExprKind::Empty)
            } else if c.is_empty() {
                node(ExprKind::All)
            } else {
                node(ExprKind::Not(Box::new(c)))
            }
        }
        Filter::ContainsAllTokens { .. }
        | Filter::ContainsAnyToken { .. }
        | Filter::ContainsTokenSequence { .. } => {
            unreachable!("FTS predicates are handled above")
        }
    })
}

fn tighten_lo(cur: Bound, new_v: ScalarValue, new_incl: bool) -> (ScalarValue, bool) {
    let Some((cur_v, cur_incl)) = cur else {
        return (new_v, new_incl);
    };
    match cmp_scalar_ordered(&cur_v, &new_v) {
        std::cmp::Ordering::Less => (new_v, new_incl),
        std::cmp::Ordering::Greater => (cur_v, cur_incl),
        std::cmp::Ordering::Equal => (cur_v, cur_incl && new_incl),
    }
}

fn tighten_hi(cur: Bound, new_v: ScalarValue, new_incl: bool) -> (ScalarValue, bool) {
    let Some((cur_v, cur_incl)) = cur else {
        return (new_v, new_incl);
    };
    match cmp_scalar_ordered(&cur_v, &new_v) {
        std::cmp::Ordering::Greater => (new_v, new_incl),
        std::cmp::Ordering::Less => (cur_v, cur_incl),
        std::cmp::Ordering::Equal => (cur_v, cur_incl && new_incl),
    }
}

fn cmp_scalar_ordered(a: &ScalarValue, b: &ScalarValue) -> std::cmp::Ordering {
    match (a, b) {
        (ScalarValue::Int(x), ScalarValue::Int(y)) => x.cmp(y),
        (ScalarValue::Uint(x), ScalarValue::Uint(y)) => x.cmp(y),
        (ScalarValue::Float(x), ScalarValue::Float(y)) => {
            let xn = if *x == 0.0 { 0.0 } else { *x };
            let yn = if *y == 0.0 { 0.0 } else { *y };
            xn.total_cmp(&yn)
        }
        (ScalarValue::String(x), ScalarValue::String(y)) => x.cmp(y),
        _ => std::cmp::Ordering::Equal,
    }
}
