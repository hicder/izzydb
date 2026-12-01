//! Rank-expression shape planning.

use izzydb_core::rank::{DecayMode, RankBy};
use izzydb_core::schema::CollectionSchema;

/// The overall shape of a normalized rank expression, which decides how it is executed.
///
/// ```text
/// Product([Bm25("body", "rust"), Saturate("stars", ..)])
///   -> Rescored { lex: Bm25(..), mult: [Saturate(..)], add: [] }
/// ```
pub(crate) enum RankShape {
    /// Only BM25 terms: plain MAXSCORE.
    Lexical,
    /// One lexical factor with multiplicative and additive row modifiers: MAXSCORE on the
    /// factor with exact rescoring.
    Rescored {
        /// The pure lexical part.
        lex: RankBy,
        /// Factors multiplying the lexical score.
        mult: Vec<RankBy>,
        /// Terms added to it.
        add: Vec<RankBy>,
    },
    /// A monotone function of one filterable attribute: stream it in score order.
    Monotone {
        /// The attribute whose order is the score order.
        attr: String,
        /// Whether higher attribute values score higher.
        descending: bool,
    },
    /// Anything else: score every row that can score above zero.
    General,
}

/// Classify a normalized rank expression.
pub(crate) fn rank_shape(schema: &CollectionSchema, norm: &RankBy) -> RankShape {
    if norm.is_pure_lexical() {
        return RankShape::Lexical;
    }
    if !norm.has_bm25() {
        return monotone_shape(schema, norm).unwrap_or(RankShape::General);
    }
    match norm {
        RankBy::Product(children) => {
            let (lex, rest): (Vec<&RankBy>, Vec<&RankBy>) =
                children.iter().partition(|c| c.has_bm25());
            if lex.len() == 1 && lex[0].is_pure_lexical() {
                RankShape::Rescored {
                    lex: lex[0].clone(),
                    mult: rest.into_iter().cloned().collect(),
                    add: Vec::new(),
                }
            } else {
                RankShape::General
            }
        }
        RankBy::Sum(children) => {
            let (lex, rest): (Vec<&RankBy>, Vec<&RankBy>) =
                children.iter().partition(|c| c.has_bm25());
            if !lex.is_empty() && lex.iter().all(|c| c.is_pure_lexical()) {
                let lex_expr = if lex.len() == 1 {
                    lex[0].clone()
                } else {
                    RankBy::Sum(lex.into_iter().cloned().collect())
                };
                RankShape::Rescored {
                    lex: lex_expr,
                    mult: Vec::new(),
                    add: rest.into_iter().cloned().collect(),
                }
            } else {
                RankShape::General
            }
        }
        _ => RankShape::General,
    }
}

/// A weighted attribute, saturation or one-sided decay with nothing for missing values.
fn monotone_shape(schema: &CollectionSchema, norm: &RankBy) -> Option<RankShape> {
    let (weight, leaf) = match norm {
        RankBy::Product(c) if c.len() == 2 => match (&c[0], &c[1]) {
            (RankBy::Const(w), leaf) => (Some(*w), leaf),
            _ => return None,
        },
        leaf => (None, leaf),
    };
    let (attr, descending, missing) = match leaf {
        RankBy::Attribute { attr, missing } | RankBy::Saturate { attr, missing, .. } => {
            (attr, true, *missing)
        }
        RankBy::Decay {
            attr,
            mode,
            missing,
            ..
        } => match mode {
            DecayMode::Forward => (attr, false, *missing),
            DecayMode::Backward => (attr, true, *missing),
            DecayMode::Symmetric => return None,
        },
        _ => return None,
    };
    let filterable = schema.get_by_name(attr).is_some_and(|e| e.filterable);
    if missing != 0.0 || !filterable || weight.is_some_and(|w| w <= 0.0) {
        return None;
    }
    Some(RankShape::Monotone {
        attr: attr.clone(),
        descending,
    })
}
