//! Per-group aggregate accumulators and group ordering.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use izzydb_core::config::AttrId;
use izzydb_core::error::{Result, TreeError};
use izzydb_core::facet::cmp_scalar_value;
use izzydb_core::group_by::{
    AggregateKind, AggregateSpec, AggregateValue, GroupSort, cmp_aggregate_value,
};
use izzydb_core::schema::{AttributeType, CollectionSchema, ScalarValue};
use izzydb_storage::column::{ColumnBlockView, ColumnDict, ColumnFsstTable, DictBlockCodes};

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

    /// Fold another accumulator with the same plan into this one.
    pub(crate) fn merge(&mut self, plan: &AggPlan, other: &GroupAcc) {
        debug_assert_eq!(self.states.len(), other.states.len());
        debug_assert_eq!(plan.specs.len(), self.states.len());
        self.rows += other.rows;
        for (state, other_state) in self.states.iter_mut().zip(&other.states) {
            match (state, other_state) {
                (AccState::Count(a), AccState::Count(b))
                | (AccState::CountPresent(a), AccState::CountPresent(b)) => *a += *b,
                (AccState::Sum(a), AccState::Sum(b)) => *a += *b,
                (
                    AccState::Avg { sum: sa, n: na },
                    AccState::Avg { sum: sb, n: nb },
                ) => {
                    *sa += *sb;
                    *na += *nb;
                }
                (AccState::Min(a), AccState::Min(b)) => {
                    if let Some(v) = b
                        && a.as_ref()
                            .is_none_or(|cur| cmp_scalar_value(v, cur) == Ordering::Less)
                    {
                        *a = Some(v.clone());
                    }
                }
                (AccState::Max(a), AccState::Max(b)) => {
                    if let Some(v) = b
                        && a.as_ref()
                            .is_none_or(|cur| cmp_scalar_value(v, cur) == Ordering::Greater)
                    {
                        *a = Some(v.clone());
                    }
                }
                _ => unreachable!("merge called with mismatched aggregate plans"),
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

/// One row's borrowed input for a planned aggregate attribute.
///
/// `Present` is enough for `COUNT(attr)`, while `Str`/`Code` lets string `MIN`/`MAX` avoid
/// constructing `ScalarValue::String` inside the row loop.
#[derive(Debug, Clone, Copy)]
pub(crate) enum AccInput<'a> {
    /// Slot absent/null (or block missing).
    Absent,
    /// Slot present, value not decoded (only `COUNT(attr)` needs it).
    Present,
    /// Boolean scalar value.
    Bool(bool),
    /// Signed integer scalar value.
    Int(i64),
    /// Unsigned integer scalar value.
    Uint(u64),
    /// Floating-point scalar value.
    Float(f64),
    /// Raw validated string value.
    Str(&'a str),
    /// Dictionary code into the current chunk's dictionary.
    Code(u32),
    /// FSST-compressed bytes into the current chunk's FSST symbol table.
    Fsst(&'a [u8]),
}

#[derive(Debug, Clone)]
enum ChunkScalar {
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
    /// Decoded string winner. FSST extrema are stored decoded (once but only when
    /// they win) so later rows compare in compressed space via
    /// `ColumnFsstTable::cmp_compressed_to_bytes` instead of decompressing both sides.
    Str(String),
    Code(u32),
}

#[derive(Debug, Clone)]
enum ChunkState {
    Count(u64),
    CountPresent(u64),
    Sum(f64),
    Avg { sum: f64, n: u64 },
    Min(Option<ChunkScalar>),
    Max(Option<ChunkScalar>),
}

/// Pre-resolved view of one aggregate attribute within a 256-slot block.
///
/// Hoists block-level dictionary inspection (`DictBlockCodes`) out of the row loop; `extract`
/// yields either a presence flag for `COUNT(attr)` or a borrowed value/code for value aggregates.
///
/// ```text
/// let block = PlanAttrBlock::new(Some(view), AttributeType::String, true, Some(&dict));
/// let input = block.extract(slot)?; // AccInput::Code(3) / AccInput::Str("foo") / ...
/// ```
#[derive(Debug, Clone, Copy)]
pub(crate) struct PlanAttrBlock<'a> {
    /// Parsed column block view, or `None` for an absent all-null block.
    view: Option<ColumnBlockView<'a>>,
    /// Declared schema type of the attribute.
    attr_type: AttributeType,
    /// Whether any aggregate on this attribute needs the actual value.
    needs_value: bool,
    /// Chunk dictionary, when this attribute is dictionary-enabled.
    dict: Option<&'a ColumnDict>,
    /// Chunk FSST symbol table, when this attribute is FSST-enabled.
    fsst: Option<&'a ColumnFsstTable>,
    /// Hoisted dictionary-code slice view for dictionary-coded blocks.
    dict_codes: Option<DictBlockCodes<'a>>,
}

impl<'a> PlanAttrBlock<'a> {
    /// Prepare block-level extraction data once per block.
    pub(crate) fn new(
        view: Option<ColumnBlockView<'a>>,
        attr_type: AttributeType,
        needs_value: bool,
        dict: Option<&'a ColumnDict>,
        fsst: Option<&'a ColumnFsstTable>,
    ) -> Self {
        let dict_codes = view
            .filter(|v| v.is_dict())
            .and_then(|v| v.dict_codes());
        Self {
            view,
            attr_type,
            needs_value,
            dict,
            fsst,
            dict_codes,
        }
    }

    /// Borrowed input for `slot` in this block.
    #[inline(always)]
    pub(crate) fn extract(&self, slot: u8) -> Result<AccInput<'a>> {
        let Some(view) = self.view else {
            return Ok(AccInput::Absent);
        };
        if !view.is_present(slot) {
            return Ok(AccInput::Absent);
        }
        if !self.needs_value {
            return Ok(AccInput::Present);
        }
        if let Some(codes) = self.dict_codes {
            if self.dict.is_none() {
                return Err(TreeError::CorruptedData(
                    "dictionary-encoded ColumnBlock requires a ColumnDict".into(),
                ));
            }
            let code = codes.code_at(slot).ok_or_else(|| {
                TreeError::CorruptedData(
                    "dictionary-encoded ColumnBlock present slot missing code".into(),
                )
            })?;
            return Ok(AccInput::Code(code));
        }
        Ok(match self.attr_type {
            AttributeType::Bool => AccInput::Bool(view.get_bool(slot).unwrap()),
            AttributeType::Int => AccInput::Int(view.get_i64(slot).unwrap()),
            AttributeType::Uint => AccInput::Uint(view.get_u64(slot).unwrap()),
            AttributeType::Float => AccInput::Float(view.get_f64(slot).unwrap()),
            AttributeType::String => {
                if view.is_fsst() {
                    let _ = self.fsst.ok_or_else(|| {
                        TreeError::CorruptedData(
                            "FSST-encoded ColumnBlock requires a ColumnFsstTable".into(),
                        )
                    })?;
                    let comp = view.fsst_bytes_at(slot).ok_or_else(|| {
                        TreeError::CorruptedData(
                            "FSST-encoded ColumnBlock present slot missing bytes".into(),
                        )
                    })?;
                    return Ok(AccInput::Fsst(comp));
                }
                let bytes = view.get_str(slot).expect("present string slot has bytes");
                let s = std::str::from_utf8(bytes).map_err(|e| {
                    TreeError::CorruptedData(format!("column string utf8: {e}"))
                })?;
                AccInput::Str(s)
            }
            other => {
                return Err(TreeError::InvariantViolation(format!(
                    "aggregate attribute has unsupported type {other:?}"
                )));
            }
        })
    }
}

/// Chunk-local accumulator: string `MIN`/`MAX` may stay as dictionary codes until the chunk ends,
/// when at most one string per group and aggregate is materialized.
///
/// ```text
/// // within one chunk: group 7, MAX(cat) sees dict codes 1, 4, 2 -> stores Code(4)
/// // at chunk end: dict.get_str(4) -> "delta" -> merge into the global GroupAcc
/// ```
#[derive(Debug, Clone)]
pub(crate) struct ChunkAcc {
    /// Rows added in this chunk.
    rows: u64,
    /// One chunk-local state per aggregation.
    states: Vec<ChunkState>,
    /// Reusable FSST decode scratch, used only when an FSST value becomes the winner.
    scratch_a: Vec<u8>,
}

fn chunk_code_bytes(dict: Option<&ColumnDict>, code: u32) -> Result<&[u8]> {
    let dict = dict.ok_or_else(|| {
        TreeError::CorruptedData("dictionary-encoded ColumnBlock requires a ColumnDict".into())
    })?;
    dict.get(code).ok_or_else(|| {
        TreeError::CorruptedData(format!(
            "ColumnBlock dictionary code {code} out of range for dictionary of {} entries",
            dict.len()
        ))
    })
}

fn input_as_f64(input: AccInput<'_>) -> Option<f64> {
    match input {
        AccInput::Int(v) => Some(v as f64),
        AccInput::Uint(v) => Some(v as f64),
        AccInput::Float(v) => Some(v),
        _ => None,
    }
}

fn fsst_table_or_err(fsst: Option<&ColumnFsstTable>) -> Result<&ColumnFsstTable> {
    fsst.ok_or_else(|| {
        TreeError::CorruptedData("FSST-encoded ColumnBlock requires a ColumnFsstTable".into())
    })
}

#[inline]
fn cmp_existing_with_input(
    existing: &ChunkScalar,
    input: AccInput<'_>,
    dict: Option<&ColumnDict>,
    fsst: Option<&ColumnFsstTable>,
) -> Result<Ordering> {
    Ok(match input {
        AccInput::Absent | AccInput::Present => Ordering::Equal,
        AccInput::Bool(v) => match existing {
            ChunkScalar::Bool(e) => e.cmp(&v),
            _ => Ordering::Equal,
        },
        AccInput::Int(v) => match existing {
            ChunkScalar::Int(e) => e.cmp(&v),
            _ => Ordering::Equal,
        },
        AccInput::Uint(v) => match existing {
            ChunkScalar::Uint(e) => e.cmp(&v),
            _ => Ordering::Equal,
        },
        AccInput::Float(v) => match existing {
            ChunkScalar::Float(e) => {
                let en = if *e == 0.0 { 0.0 } else { *e };
                let vn = if v == 0.0 { 0.0 } else { v };
                en.total_cmp(&vn)
            }
            _ => Ordering::Equal,
        },
        AccInput::Str(s) => match existing {
            ChunkScalar::Str(e) => e.as_bytes().cmp(s.as_bytes()),
            ChunkScalar::Code(code) => {
                chunk_code_bytes(dict, *code)?.cmp(s.as_bytes())
            }
            _ => Ordering::Equal,
        },
        AccInput::Fsst(comp) => {
            let table = fsst_table_or_err(fsst)?;
            match existing {
                // `cmp_compressed_to_bytes` orders the incoming (compressed) value
                // against the stored winner; reverse it to order existing vs input.
                // Losing rows never decompress anything.
                ChunkScalar::Str(e) => {
                    table.cmp_compressed_to_bytes(comp, e.as_bytes())?.reverse()
                }
                ChunkScalar::Code(code) => {
                    let dict_bytes = chunk_code_bytes(dict, *code)?;
                    table
                        .cmp_compressed_to_bytes(comp, dict_bytes)?
                        .reverse()
                }
                _ => Ordering::Equal,
            }
        }
        AccInput::Code(code) => {
            let dict = dict.ok_or_else(|| {
                TreeError::CorruptedData(
                    "dictionary-encoded ColumnBlock requires a ColumnDict".into(),
                )
            })?;
            if code as usize >= dict.len() {
                return Err(TreeError::CorruptedData(format!(
                    "ColumnBlock dictionary code {code} out of range for dictionary of {} entries",
                    dict.len()
                )));
            }
            match existing {
                ChunkScalar::Code(existing_code) if dict.is_sorted() => existing_code.cmp(&code),
                ChunkScalar::Code(existing_code) => {
                    let bytes = dict.get(code).expect("validated dictionary code");
                    let existing_bytes = dict
                        .get(*existing_code)
                        .ok_or_else(|| {
                            TreeError::CorruptedData(format!(
                                "ColumnBlock dictionary code {existing_code} out of range for dictionary of {} entries",
                                dict.len()
                            ))
                        })?;
                    existing_bytes.cmp(bytes)
                }
                ChunkScalar::Str(s) => s
                    .as_bytes()
                    .cmp(dict.get(code).expect("validated dictionary code")),
                _ => Ordering::Equal,
            }
        }
    })
}

#[inline]
fn input_to_chunk_scalar(
    input: AccInput<'_>,
    dict: Option<&ColumnDict>,
    fsst: Option<&ColumnFsstTable>,
    scratch: &mut Vec<u8>,
) -> Result<Option<ChunkScalar>> {
    Ok(match input {
        AccInput::Absent | AccInput::Present => None,
        AccInput::Bool(v) => Some(ChunkScalar::Bool(v)),
        AccInput::Int(v) => Some(ChunkScalar::Int(v)),
        AccInput::Uint(v) => Some(ChunkScalar::Uint(v)),
        AccInput::Float(v) => Some(ChunkScalar::Float(if v == 0.0 { 0.0 } else { v })),
        AccInput::Str(s) => Some(ChunkScalar::Str(s.to_owned())),
        AccInput::Code(code) => {
            let dict = dict.ok_or_else(|| {
                TreeError::CorruptedData(
                    "dictionary-encoded ColumnBlock requires a ColumnDict".into(),
                )
            })?;
            if code as usize >= dict.len() {
                return Err(TreeError::CorruptedData(format!(
                    "ColumnBlock dictionary code {code} out of range for dictionary of {} entries",
                    dict.len()
                )));
            }
            Some(ChunkScalar::Code(code))
        }
        // FSST winners are stored decoded so later rows compare in compressed space.
        AccInput::Fsst(comp) => {
            let table = fsst_table_or_err(fsst)?;
            let decoded = table.decompress_into(comp, scratch)?;
            Some(ChunkScalar::Str(decoded.to_owned()))
        }
    })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn update_extreme(
    cur: &mut Option<ChunkScalar>,
    input: AccInput<'_>,
    dict: Option<&ColumnDict>,
    fsst: Option<&ColumnFsstTable>,
    scratch_a: &mut Vec<u8>,
    want_max: bool,
) -> Result<()> {
    if matches!(input, AccInput::Absent | AccInput::Present) {
        return Ok(());
    }
    if let Some(existing) = cur.as_ref() {
        let ord = cmp_existing_with_input(existing, input, dict, fsst)?;
        if (want_max && ord == Ordering::Less) || (!want_max && ord == Ordering::Greater) {
            // An FSST winner replaces a decoded string winner in place, reusing its
            // allocation; only the winning value is ever decompressed.
            if let AccInput::Fsst(comp) = input
                && let Some(ChunkScalar::Str(s)) = cur.as_mut()
            {
                let table = fsst_table_or_err(fsst)?;
                let decoded = table.decompress_into(comp, scratch_a)?;
                s.clear();
                s.push_str(decoded);
            } else {
                *cur = input_to_chunk_scalar(input, dict, fsst, scratch_a)?;
            }
        }
    } else {
        *cur = input_to_chunk_scalar(input, dict, fsst, scratch_a)?;
    }
    Ok(())
}

impl ChunkAcc {
    /// An empty chunk-local accumulator for `plan`.
    pub(crate) fn new(plan: &AggPlan) -> Self {
        let states = plan
            .specs
            .iter()
            .map(|spec| match &spec.kind {
                AggregateKind::Count => ChunkState::Count(0),
                AggregateKind::CountPresent(_) => ChunkState::CountPresent(0),
                AggregateKind::Sum(_) => ChunkState::Sum(0.0),
                AggregateKind::Avg(_) => ChunkState::Avg { sum: 0.0, n: 0 },
                AggregateKind::Min(_) => ChunkState::Min(None),
                AggregateKind::Max(_) => ChunkState::Max(None),
            })
            .collect();
        Self {
            rows: 0,
            states,
            scratch_a: Vec::new(),
        }
    }

    /// Add one row, pulling each aggregate's input lazily from `input(plan_attr_idx)`.
    ///
    /// `COUNT(*)` consumes no input and `COUNT(attr)` only needs presence, so dictionary/string
    /// slots are not decoded unless a value-consuming aggregate asks for them.
    #[inline(always)]
    pub(crate) fn add_row<'a>(
        &mut self,
        plan: &AggPlan,
        blocks: &[PlanAttrBlock<'a>],
        slot: u8,
    ) -> Result<()> {
        self.rows += 1;
        let mut scratch_a = std::mem::take(&mut self.scratch_a);
        for (state, slot_idx) in self.states.iter_mut().zip(&plan.slots) {
            match state {
                ChunkState::Count(n) => *n += 1,
                ChunkState::CountPresent(n) => {
                    if let Some(s) = *slot_idx
                        && !matches!(blocks[s].extract(slot)?, AccInput::Absent)
                    {
                        *n += 1;
                    }
                }
                ChunkState::Sum(sum) => {
                    if let Some(s) = *slot_idx
                        && let Some(v) = input_as_f64(blocks[s].extract(slot)?)
                    {
                        *sum += v;
                    }
                }
                ChunkState::Avg { sum, n } => {
                    if let Some(s) = *slot_idx
                        && let Some(v) = input_as_f64(blocks[s].extract(slot)?)
                    {
                        *sum += v;
                        *n += 1;
                    }
                }
                ChunkState::Min(cur) => {
                    if let Some(s) = *slot_idx {
                        update_extreme(
                            cur,
                            blocks[s].extract(slot)?,
                            blocks[s].dict,
                            blocks[s].fsst,
                            &mut scratch_a,
                            false,
                        )?;
                    }
                }
                ChunkState::Max(cur) => {
                    if let Some(s) = *slot_idx {
                        update_extreme(
                            cur,
                            blocks[s].extract(slot)?,
                            blocks[s].dict,
                            blocks[s].fsst,
                            &mut scratch_a,
                            true,
                        )?;
                    }
                }
            }
        }
        self.scratch_a = scratch_a;
        Ok(())
    }

    /// Resolve any dictionary-code extrema and convert to a global [`GroupAcc`].
    pub(crate) fn into_group_acc(
        self,
        plan: &AggPlan,
        dicts: &[Option<&ColumnDict>],
        _fssts: &[Option<&ColumnFsstTable>],
    ) -> Result<GroupAcc> {
        let mut states = Vec::with_capacity(self.states.len());
        for (idx, state) in self.states.into_iter().enumerate() {
            let dict = plan
                .slots
                .get(idx)
                .copied()
                .flatten()
                .and_then(|s| dicts.get(s).copied().flatten());
            let resolve = |value: ChunkScalar| -> Result<ScalarValue> {
                Ok(match value {
                    ChunkScalar::Bool(v) => ScalarValue::Bool(v),
                    ChunkScalar::Int(v) => ScalarValue::Int(v),
                    ChunkScalar::Uint(v) => ScalarValue::Uint(v),
                    ChunkScalar::Float(v) => ScalarValue::Float(v),
                    ChunkScalar::Str(s) => ScalarValue::String(s),
                    ChunkScalar::Code(code) => {
                        let dict = dict.ok_or_else(|| {
                            TreeError::CorruptedData(
                                "dictionary-encoded ColumnBlock requires a ColumnDict".into(),
                            )
                        })?;
                        let s = dict.get_str(code).ok_or_else(|| {
                            TreeError::CorruptedData(format!(
                                "ColumnBlock dictionary code {code} out of range for dictionary of {} entries",
                                dict.len()
                            ))
                        })?;
                        ScalarValue::String(s.to_owned())
                    }
                })
            };
            states.push(match state {
                ChunkState::Count(n) => AccState::Count(n),
                ChunkState::CountPresent(n) => AccState::CountPresent(n),
                ChunkState::Sum(v) => AccState::Sum(v),
                ChunkState::Avg { sum, n } => AccState::Avg { sum, n },
                ChunkState::Min(v) => AccState::Min(match v {
                    Some(v) => Some(resolve(v)?),
                    None => None,
                }),
                ChunkState::Max(v) => AccState::Max(match v {
                    Some(v) => Some(resolve(v)?),
                    None => None,
                }),
            });
        }
        Ok(GroupAcc {
            rows: self.rows,
            states,
        })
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
