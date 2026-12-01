//! Order-preserving encodings of predicate operands.

use izzydb_core::config::AttrId;
use izzydb_core::error::{Result, TreeError};
use izzydb_core::schema::{CollectionSchema, ScalarValue, SchemaEntry};
use izzydb_storage::codec::{
    ZoneEntry, encode_f64_ordered, encode_i64_ordered, encode_str_ordered, ordered_type_tag,
};

use super::logical::Bound;

/// One encoded range bound: ordered value bytes and whether the bound is inclusive.
pub(crate) type EncodedBound = Option<(Vec<u8>, bool)>;

/// A range predicate encoded against the attribute it tests.
///
/// ```text
/// price < 10.0  ->  EncodedRange { attr: 3, tag: TAG_F64, lo: None, hi: Some((.., false)) }
/// ```
#[derive(Debug, Clone)]
pub(crate) struct EncodedRange {
    /// Schema id of the attribute.
    pub attr: AttrId,
    /// Ordered type tag of its values in postings, counts and zone maps.
    pub tag: u8,
    /// Lower bound.
    pub lo: EncodedBound,
    /// Upper bound.
    pub hi: EncodedBound,
}

impl EncodedRange {
    /// Encode the bounds of a range on `attr`.
    pub(crate) fn new(
        schema: &CollectionSchema,
        attr: &str,
        lo: &Bound,
        hi: &Bound,
    ) -> Result<Self> {
        let entry = lookup(schema, attr)?;
        let tag = ordered_type_tag(entry.attr_type)?;
        let enc = |v: &ScalarValue| -> Result<Vec<u8>> {
            match v {
                ScalarValue::Int(x) => Ok(encode_i64_ordered(*x).to_vec()),
                ScalarValue::Uint(x) => Ok(x.to_be_bytes().to_vec()),
                ScalarValue::Float(x) => Ok(encode_f64_ordered(*x)?.to_vec()),
                ScalarValue::String(s) => {
                    let mut out = Vec::with_capacity(s.len() + 2);
                    encode_str_ordered(s.as_bytes(), &mut out);
                    Ok(out)
                }
                other => Err(TreeError::InvalidFilter(format!(
                    "invalid range bound value {other:?}"
                ))),
            }
        };
        let encode = |bound: &Bound| -> Result<EncodedBound> {
            bound
                .as_ref()
                .map(|(v, incl)| Ok((enc(v)?, *incl)))
                .transpose()
        };
        Ok(Self {
            attr: entry.id,
            tag,
            lo: encode(lo)?,
            hi: encode(hi)?,
        })
    }

    /// Whether no value can satisfy both bounds.
    pub(crate) fn is_empty(&self) -> bool {
        match (&self.lo, &self.hi) {
            (Some((lo, lo_incl)), Some((hi, hi_incl))) => match lo.cmp(hi) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Equal => !(*lo_incl && *hi_incl),
                std::cmp::Ordering::Less => false,
            },
            _ => false,
        }
    }

    /// First value key a forward scan needs to visit.
    pub(crate) fn start(&self) -> &[u8] {
        self.lo.as_ref().map_or(&[][..], |(b, _)| b.as_slice())
    }

    /// Whether `val` is below the lower bound.
    #[inline]
    pub(crate) fn before(&self, val: &[u8]) -> bool {
        self.lo
            .as_ref()
            .is_some_and(|(lo, incl)| val < lo.as_slice() || (!incl && val == lo.as_slice()))
    }

    /// Whether `val` is above the upper bound.
    #[inline]
    pub(crate) fn past(&self, val: &[u8]) -> bool {
        self.hi
            .as_ref()
            .is_some_and(|(hi, incl)| val > hi.as_slice() || (!incl && val == hi.as_slice()))
    }

    /// Whether a segment whose values span `zone` can hold a match.
    pub(crate) fn overlaps(&self, zone: &ZoneEntry) -> bool {
        !self.past(&zone.min) && !self.before(&zone.max)
    }
}

/// Resolve `attr` in `schema`.
pub(crate) fn lookup<'s>(schema: &'s CollectionSchema, attr: &str) -> Result<&'s SchemaEntry> {
    schema
        .get_by_name(attr)
        .ok_or_else(|| TreeError::InvalidFilter(format!("unknown attribute '{attr}'")))
}
