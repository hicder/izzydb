//! Rank-expression helpers used during execution.


use izzydb_core::filter::Filter;
use izzydb_core::rank::RankBy;



// ------------------------------------------------------------------------------------------
// Compiled per-row evaluation tree
// ------------------------------------------------------------------------------------------

use super::*;

pub(super) fn positive_support(expr: &RankBy) -> Option<Filter> {
    match expr {
        RankBy::Filter(f) => Some((**f).clone()),
        RankBy::Product(children) => {
            let parts: Vec<Filter> = children
                .iter()
                .filter(|c| !matches!(c, RankBy::Const(_)))
                .filter_map(positive_support)
                .collect();
            match parts.len() {
                0 => None,
                1 => parts.into_iter().next(),
                _ => Some(Filter::And(parts)),
            }
        }
        RankBy::Sum(children) | RankBy::Max(children) => {
            let parts: Option<Vec<Filter>> = children.iter().map(positive_support).collect();
            parts.map(|p| {
                if p.len() == 1 {
                    p.into_iter().next().unwrap()
                } else {
                    Filter::Or(p)
                }
            })
        }
        _ => None,
    }
}

pub(crate) struct LexModifier {
    pub(super) mult: Option<Node>,
    pub(super) add: Option<Node>,
    pub(super) mult_ub: f32,
    pub(super) add_ub: f32,
}

// ------------------------------------------------------------------------------------------
// Collection integration
// ------------------------------------------------------------------------------------------
