//! Join operator forms and strategy choice.
//!
//! [`classify_join`] derives one [`JoinForm`] per join node from its spec;
//! the form names the executors that can run the join. [`choose_join_strategy`]
//! picks one of them from size facts and the thresholds in
//! [`KeyedHashJoinStrategyOptions`]. Capability admission, the compiled join
//! plan, the bounded executor's refinement, and the join-strategy metric rows
//! read these two functions.

use arrow::datatypes::{DataType, Schema};

use super::{
    ast_residual::join_residual_refusal,
    join_strategy::{JoinStrategy, JoinStrategyChoice, JoinStrategyEvidence},
    rejection::{Reason, Rejection, RejectionOwner},
};
use crate::{
    error::{QueryError, QueryErrorCode, Result},
    plan::{JoinNode, JoinSide, JoinType, NodeId, QueryPlan, estimated_output_bytes, estimated_output_rows},
};

/// Threshold policy used by capability admission and runtime keyed-hash join
/// strategy selection.
///
/// This is an expert Rust surface only. Keep server/session/user-facing settings
/// out until the admission and runtime contracts have a reviewed tuning model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct KeyedHashJoinStrategyOptions {
    pub(super) large_keyed_hash_build_row_threshold: u64,
    pub(super) large_keyed_hash_build_bytes_threshold: u64,
    pub(super) large_keyed_hash_probe_bytes_threshold: u64,
    pub(super) small_reusable_hash_build_row_threshold: u64,
    pub(super) small_reusable_hash_build_bytes_threshold: u64,
    pub(super) small_one_shot_probe_bytes_threshold: u64,
    pub(super) max_small_probe_left_one_shot_build_row_threshold: u64,
    pub(super) max_small_probe_left_one_shot_build_bytes_threshold: u64,
}

impl KeyedHashJoinStrategyOptions {
    /// Past this build scale, reusable hash residency is risky enough to prefer partitioning.
    pub(crate) const DEFAULT_LARGE_KEYED_HASH_BUILD_ROW_THRESHOLD: u64 = 64_000_000;
    /// Byte-size large-build gate used alongside row evidence.
    pub(crate) const DEFAULT_LARGE_KEYED_HASH_BUILD_BYTES_THRESHOLD: u64 = 8 * 1024 * 1024 * 1024;
    /// Large probes can turn one reusable build into too much gather/output pressure.
    pub(crate) const DEFAULT_LARGE_KEYED_HASH_PROBE_BYTES_THRESHOLD: u64 = 2 * 1024 * 1024 * 1024;
    /// Builds below this row scale are cheap enough to prebuild even for one probe.
    pub(crate) const DEFAULT_SMALL_REUSABLE_HASH_BUILD_ROW_THRESHOLD: u64 = 1_000_000;
    /// Byte-size small-build gate used alongside row evidence.
    pub(crate) const DEFAULT_SMALL_REUSABLE_HASH_BUILD_BYTES_THRESHOLD: u64 = 64 * 1024 * 1024;
    /// Small probes avoid the scheduling overhead of the partitioned path.
    pub(crate) const DEFAULT_SMALL_ONE_SHOT_PROBE_BYTES_THRESHOLD: u64 = 256 * 1024 * 1024;
    /// Large-but-contained right builds can still be cheaper than partitioning
    /// when a left join's preserved probe side is already small.
    pub(crate) const DEFAULT_MAX_SMALL_PROBE_LEFT_ONE_SHOT_BUILD_ROW_THRESHOLD: u64 = 128_000_000;
    /// Byte guard paired with
    /// [`DEFAULT_MAX_SMALL_PROBE_LEFT_ONE_SHOT_BUILD_ROW_THRESHOLD`](Self::DEFAULT_MAX_SMALL_PROBE_LEFT_ONE_SHOT_BUILD_ROW_THRESHOLD).
    pub(crate) const DEFAULT_MAX_SMALL_PROBE_LEFT_ONE_SHOT_BUILD_BYTES_THRESHOLD: u64 = 2 * 1024 * 1024 * 1024;

    /// Build row threshold used to classify a keyed hash build as large.
    pub fn large_keyed_hash_build_row_threshold(&self) -> u64 {
        self.large_keyed_hash_build_row_threshold
    }

    /// Build byte threshold used alongside row evidence to classify a large build.
    pub fn large_keyed_hash_build_bytes_threshold(&self) -> u64 {
        self.large_keyed_hash_build_bytes_threshold
    }

    /// Probe byte threshold used when considering partitioned execution.
    pub fn large_keyed_hash_probe_bytes_threshold(&self) -> u64 {
        self.large_keyed_hash_probe_bytes_threshold
    }

    /// Build row bound for considering a reusable hash build even for one probe.
    pub fn small_reusable_hash_build_row_threshold(&self) -> u64 {
        self.small_reusable_hash_build_row_threshold
    }

    /// Build byte bound paired with the small reusable-build row threshold.
    pub fn small_reusable_hash_build_bytes_threshold(&self) -> u64 {
        self.small_reusable_hash_build_bytes_threshold
    }

    /// Probe byte bound under which a one-shot join can avoid partitioning.
    pub fn small_one_shot_probe_bytes_threshold(&self) -> u64 {
        self.small_one_shot_probe_bytes_threshold
    }

    /// Maximum build rows for the one-shot left-join path with a small probe.
    pub fn max_small_probe_left_one_shot_build_row_threshold(&self) -> u64 {
        self.max_small_probe_left_one_shot_build_row_threshold
    }

    /// Maximum build bytes for the one-shot left-join path with a small probe.
    pub fn max_small_probe_left_one_shot_build_bytes_threshold(&self) -> u64 {
        self.max_small_probe_left_one_shot_build_bytes_threshold
    }

    /// Validates internal consistency for keyed hash-join strategy thresholds.
    ///
    /// Zero remains accepted because this policy is still an expert Rust surface
    /// and callers may use zero to disable narrow strategy branches. The checks
    /// only reject threshold orderings that make "small" and "large" evidence
    /// overlap contradictorily.
    pub fn validate(&self) -> Result<()> {
        validate_keyed_hash_join_threshold_order(
            "large_keyed_hash_build_row_threshold",
            self.large_keyed_hash_build_row_threshold,
            "small_reusable_hash_build_row_threshold",
            self.small_reusable_hash_build_row_threshold,
        )?;
        validate_keyed_hash_join_threshold_order(
            "large_keyed_hash_build_bytes_threshold",
            self.large_keyed_hash_build_bytes_threshold,
            "small_reusable_hash_build_bytes_threshold",
            self.small_reusable_hash_build_bytes_threshold,
        )?;
        validate_keyed_hash_join_threshold_order(
            "large_keyed_hash_probe_bytes_threshold",
            self.large_keyed_hash_probe_bytes_threshold,
            "small_one_shot_probe_bytes_threshold",
            self.small_one_shot_probe_bytes_threshold,
        )?;
        Ok(())
    }

    /// Sets the large-build row threshold. Call [`Self::validate`] to check
    /// its ordering against the small reusable-build threshold.
    pub fn with_large_keyed_hash_build_row_threshold(mut self, rows: u64) -> Self {
        self.large_keyed_hash_build_row_threshold = rows;
        self
    }

    /// Sets the large-build threshold in bytes. Call [`Self::validate`] to
    /// check its ordering against the small reusable-build byte threshold.
    pub fn with_large_keyed_hash_build_bytes_threshold(mut self, bytes: u64) -> Self {
        self.large_keyed_hash_build_bytes_threshold = bytes;
        self
    }

    #[cfg(test)]
    pub fn with_large_keyed_hash_probe_bytes_threshold(mut self, bytes: u64) -> Self {
        self.large_keyed_hash_probe_bytes_threshold = bytes;
        self
    }

    /// Sets the small reusable-build row threshold. This setter does not
    /// validate its ordering against the large-build threshold.
    pub fn with_small_reusable_hash_build_row_threshold(mut self, rows: u64) -> Self {
        self.small_reusable_hash_build_row_threshold = rows;
        self
    }

    /// Sets the small reusable-build byte threshold. This setter does not
    /// validate its ordering against the large-build byte threshold.
    pub fn with_small_reusable_hash_build_bytes_threshold(mut self, bytes: u64) -> Self {
        self.small_reusable_hash_build_bytes_threshold = bytes;
        self
    }

    #[cfg(test)]
    pub fn with_small_one_shot_probe_bytes_threshold(mut self, bytes: u64) -> Self {
        self.small_one_shot_probe_bytes_threshold = bytes;
        self
    }
}

fn validate_keyed_hash_join_threshold_order(
    large_field: &'static str,
    large_value: u64,
    small_field: &'static str,
    small_value: u64,
) -> Result<()> {
    if large_value != 0 && small_value != 0 && large_value < small_value {
        return Err(QueryError::new(
            QueryErrorCode::InvalidConfiguration,
            "query_engine.keyed_hash_join_strategy_options.validate",
            "keyed hash-join strategy threshold ordering is inconsistent",
        )
        .with_fact("large_field", large_field)
        .with_fact("large_value", large_value)
        .with_fact("small_field", small_field)
        .with_fact("small_value", small_value)
        .with_fact("reason", "large_threshold_below_small_threshold"));
    }
    Ok(())
}

impl Default for KeyedHashJoinStrategyOptions {
    fn default() -> Self {
        Self {
            large_keyed_hash_build_row_threshold: Self::DEFAULT_LARGE_KEYED_HASH_BUILD_ROW_THRESHOLD,
            large_keyed_hash_build_bytes_threshold: Self::DEFAULT_LARGE_KEYED_HASH_BUILD_BYTES_THRESHOLD,
            large_keyed_hash_probe_bytes_threshold: Self::DEFAULT_LARGE_KEYED_HASH_PROBE_BYTES_THRESHOLD,
            small_reusable_hash_build_row_threshold: Self::DEFAULT_SMALL_REUSABLE_HASH_BUILD_ROW_THRESHOLD,
            small_reusable_hash_build_bytes_threshold: Self::DEFAULT_SMALL_REUSABLE_HASH_BUILD_BYTES_THRESHOLD,
            small_one_shot_probe_bytes_threshold: Self::DEFAULT_SMALL_ONE_SHOT_PROBE_BYTES_THRESHOLD,
            max_small_probe_left_one_shot_build_row_threshold:
                Self::DEFAULT_MAX_SMALL_PROBE_LEFT_ONE_SHOT_BUILD_ROW_THRESHOLD,
            max_small_probe_left_one_shot_build_bytes_threshold:
                Self::DEFAULT_MAX_SMALL_PROBE_LEFT_ONE_SHOT_BUILD_BYTES_THRESHOLD,
        }
    }
}

/// Size evidence one keyed hash join is chosen from.
///
/// Planning fills the estimates and leaves `observed_build_rows` unobserved
/// and `build_key_unique` empty; the bounded executor refines the same struct
/// while the build side streams in and again once it is materialized, so the
/// choice can move from the planned strategy to the one the observed sizes
/// justify. Plan estimates bound the build from above. A partial observation
/// still counts a large estimate as large-build evidence, and only a complete
/// observation replaces it. A `probe_reuse_count` above one, or a
/// `build_artifact_id` on the join, means several probes read one build, and
/// the reusable hash table is then kept whatever its size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyedHashJoinStrategyInputFacts {
    #[doc(hidden)]
    pub estimated_build_rows: Option<u64>,
    #[doc(hidden)]
    pub observed_build_rows: ObservedBuildRows,
    /// Build bytes: the estimate at planning time, the larger of the estimate
    /// and the bytes consumed so far under a partial observation, and the
    /// materialized bytes under a complete one.
    #[doc(hidden)]
    pub build_side_bytes: Option<u64>,
    #[doc(hidden)]
    pub probe_side_bytes: Option<u64>,
    #[doc(hidden)]
    pub estimated_output_rows: Option<u64>,
    #[doc(hidden)]
    pub estimated_output_bytes: Option<u64>,
    /// Whether every build key value is distinct, once measured. Only a left
    /// join reads it; see
    /// [`keyed_hash_join_strategy_should_probe_left_one_shot_build_key_uniqueness`].
    #[doc(hidden)]
    pub build_key_unique: Option<bool>,
    /// Probes that read this build. Planning reports one.
    #[doc(hidden)]
    pub probe_reuse_count: u64,
    /// Whether every build key type supports the hash table pre-build
    /// reservation; nested Arrow types do not.
    #[doc(hidden)]
    pub reusable_prebuild_supported: bool,
}

/// How much of a join's build side has been counted when a strategy is chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObservedBuildRows {
    /// Nothing is materialized yet, as at planning time.
    Unobserved,
    /// Rows of the build chunks consumed so far; more chunks may follow.
    Partial(u64),
    /// Rows of the whole materialized build side.
    Complete(u64),
}

impl ObservedBuildRows {
    /// The rows counted so far, if any.
    pub const fn rows(self) -> Option<u64> {
        match self {
            Self::Unobserved => None,
            Self::Partial(rows) | Self::Complete(rows) => Some(rows),
        }
    }

    /// Whether the count covers the whole build side.
    pub const fn is_complete(self) -> bool {
        matches!(self, Self::Complete(_))
    }
}

/// Join types the keyless conditional executor runs. A left join must build
/// its right side and a semi or anti join its left; cross and mark joins have
/// no keyless conditional form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KeylessConditionalJoinKind {
    Inner,
    Left,
    Full,
    LeftSemi,
    LeftAnti,
}

/// The operator form of one join node, derived once from its spec.
///
/// Each form names the executors that can run the join
/// ([`JoinForm::strategies`]); strategy choice picks among them from size
/// facts and never widens the set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JoinForm {
    /// Equality keys without a residual: an inner join, a left join that
    /// builds its right side, or a full join.
    KeyedEqui,
    /// An inner join, or a semi join that builds its right side, with equality
    /// keys and a residual the mixed join's AST does not evaluate, which runs
    /// as a filter after matching. The semi join keeps each left row that has a
    /// pair passing the filter.
    KeyedEquiPostFilter,
    /// Equality keys without a residual: a semi, anti, or mark join that
    /// builds its right side and outputs only left columns.
    KeyedFilteredSemiAnti,
    /// Equality keys without a residual: a semi or anti join that builds its
    /// left side and is not null-aware. Each right chunk marks the left rows
    /// it matches, so the right side streams without being retained.
    KeyedLeftMatch,
    /// Equality keys and a residual the mixed join evaluates while matching.
    /// `left_match` marks a semi or anti join that builds its left side.
    KeyedResidual { left_match: bool },
    /// A residual without equality keys.
    KeylessConditional(KeylessConditionalJoinKind),
    /// A left (building its right side) or full join without keys or residual.
    KeylessOuterCross,
    /// A cross join without keys or residual.
    ProjectedCross,
}

impl JoinForm {
    /// Every strategy that can execute this form.
    pub fn strategies(self) -> &'static [JoinStrategy] {
        match self {
            Self::KeyedEqui => {
                &[JoinStrategy::ReusableHashEqui, JoinStrategy::OneShotEqui, JoinStrategy::PartitionedHashEqui]
            },
            Self::KeyedEquiPostFilter => &[JoinStrategy::OneShotEqui],
            Self::KeyedFilteredSemiAnti => &[JoinStrategy::FilteredSemiAnti],
            Self::KeyedLeftMatch => &[JoinStrategy::HashLeftMatch],
            Self::KeyedResidual { left_match: false } => {
                &[JoinStrategy::MixedKeyedResidual, JoinStrategy::PartitionedMixedKeyedResidual]
            },
            Self::KeyedResidual { left_match: true } => &[JoinStrategy::MixedKeyedResidual],
            Self::KeylessConditional(KeylessConditionalJoinKind::Inner) => {
                &[JoinStrategy::KeylessConditional { join_type: KeylessConditionalJoinKind::Inner }]
            },
            Self::KeylessConditional(KeylessConditionalJoinKind::Left) => {
                &[JoinStrategy::KeylessConditional { join_type: KeylessConditionalJoinKind::Left }]
            },
            Self::KeylessConditional(KeylessConditionalJoinKind::Full) => {
                &[JoinStrategy::KeylessConditional { join_type: KeylessConditionalJoinKind::Full }]
            },
            Self::KeylessConditional(KeylessConditionalJoinKind::LeftSemi) => {
                &[JoinStrategy::KeylessConditional { join_type: KeylessConditionalJoinKind::LeftSemi }]
            },
            Self::KeylessConditional(KeylessConditionalJoinKind::LeftAnti) => {
                &[JoinStrategy::KeylessConditional { join_type: KeylessConditionalJoinKind::LeftAnti }]
            },
            Self::KeylessOuterCross => &[JoinStrategy::KeylessOuterCross],
            Self::ProjectedCross => &[JoinStrategy::ProjectedCross],
        }
    }

    /// Whether the build runs ahead of other ready work. A filtered semi,
    /// anti, or mark build is a key set the probe side waits on.
    pub fn builds_first(self) -> bool {
        self == Self::KeyedFilteredSemiAnti
    }
}

/// Classifies a join node into the operator form that executes it, or
/// rejects a join no native executor runs. `inputs` are the schemas of the
/// join's inputs in order ([`join_input_schemas`]), which type the residual.
///
/// A residual runs while matching when the join AST evaluates all of it
/// ([`join_residual_refusal`]). Otherwise it runs as a filter over the matched
/// pairs. That keeps SQL semantics only for the joins
/// [`keyed_join_filters_matched_pairs`] names, because for any other the set of
/// unmatched rows would change. Those are rejected, and the rejection names the
/// subexpression the AST refuses.
pub(crate) fn classify_join(
    node_id: NodeId,
    join: &JoinNode,
    inputs: &[&Schema],
) -> std::result::Result<JoinForm, Rejection> {
    let spec = &join.spec;
    let rejection = |reason| {
        Rejection::new(
            RejectionOwner::Node(node_id),
            reason,
            [
                ("node_id", node_id.to_string()),
                ("join_type", spec.join_type.to_string()),
                ("key_count", spec.keys.len().to_string()),
                ("has_residual", spec.residual_predicate.is_some().to_string()),
                ("build_side", spec.build_side.to_string()),
            ],
        )
    };
    // The mark column is an output that the projection does not list.
    if spec.output_projection.is_empty() && spec.join_type.mark_column().is_none() {
        return Err(rejection(Reason::UnsupportedJoinNodeCapability));
    }
    // Semi, anti, and mark joins output only left columns; node validation
    // rejects any other projection, so the forms below need not check it.
    let build_right = spec.build_side == JoinSide::Right;
    let ast_refusal = join_residual_refusal(join, inputs);
    let form = match (spec.keys.is_empty(), &spec.residual_predicate) {
        (false, None) => match spec.join_type {
            JoinType::Inner | JoinType::Full => Some(JoinForm::KeyedEqui),
            JoinType::Left => build_right.then_some(JoinForm::KeyedEqui),
            JoinType::LeftMark { .. } => build_right.then_some(JoinForm::KeyedFilteredSemiAnti),
            JoinType::LeftSemi | JoinType::LeftAnti { .. } if build_right => Some(JoinForm::KeyedFilteredSemiAnti),
            // Null-aware anti semantics read the whole right side's nulls and
            // emptiness; only the filtered semi/anti executor implements them.
            JoinType::LeftSemi | JoinType::LeftAnti { .. } => {
                (!spec.join_type.is_null_aware()).then_some(JoinForm::KeyedLeftMatch)
            },
            JoinType::Cross => None,
        },
        (false, Some(_)) => {
            // Null-aware anti semantics are implemented only by the filtered
            // semi/anti executor, which takes no residual.
            let left_match = matches!(spec.join_type, JoinType::LeftSemi | JoinType::LeftAnti { .. }) && !build_right;
            let mixed = !spec.join_type.is_null_aware()
                && match spec.join_type {
                    JoinType::Inner | JoinType::Full | JoinType::LeftSemi | JoinType::LeftAnti { .. } => true,
                    JoinType::Left => build_right,
                    JoinType::Cross | JoinType::LeftMark { .. } => false,
                };
            let post_filter =
                ast_refusal.is_some() && keyed_join_filters_matched_pairs(&spec.join_type, spec.build_side);
            mixed.then_some(if post_filter {
                JoinForm::KeyedEquiPostFilter
            } else {
                JoinForm::KeyedResidual { left_match }
            })
        },
        (true, Some(_)) => match spec.join_type {
            JoinType::Inner => Some(KeylessConditionalJoinKind::Inner),
            JoinType::Left => build_right.then_some(KeylessConditionalJoinKind::Left),
            JoinType::Full => Some(KeylessConditionalJoinKind::Full),
            JoinType::LeftSemi => (!build_right).then_some(KeylessConditionalJoinKind::LeftSemi),
            JoinType::LeftAnti { .. } => (!build_right).then_some(KeylessConditionalJoinKind::LeftAnti),
            JoinType::Cross | JoinType::LeftMark { .. } => None,
        }
        .map(JoinForm::KeylessConditional),
        (true, None) => match spec.join_type {
            JoinType::Left => build_right.then_some(JoinForm::KeylessOuterCross),
            JoinType::Full => Some(JoinForm::KeylessOuterCross),
            JoinType::Cross => Some(JoinForm::ProjectedCross),
            JoinType::Inner | JoinType::LeftSemi | JoinType::LeftAnti { .. } | JoinType::LeftMark { .. } => None,
        },
    };
    let form = form.ok_or_else(|| rejection(Reason::UnsupportedJoinNodeCapability))?;
    match ast_refusal {
        Some(refusal) if form != JoinForm::KeyedEquiPostFilter => {
            let mut rejection = rejection(Reason::UnsupportedJoinResidualExpressionCapability);
            rejection.facts.extend(refusal.facts());
            Err(rejection)
        },
        _ => Ok(form),
    }
}

/// Whether a join of `join_type` with equality keys that builds `build_side`
/// runs a residual the mixed join cannot evaluate as a filter over its
/// key-matched pairs ([`JoinForm::KeyedEquiPostFilter`]). That holds for an
/// inner join, and for a semi join in the orientation the one-shot filter
/// executor runs, building its right side. Native lowering reads it to report
/// why a residual of any other join cannot run natively.
pub fn keyed_join_filters_matched_pairs(join_type: &JoinType, build_side: JoinSide) -> bool {
    *join_type == JoinType::Inner || (*join_type == JoinType::LeftSemi && build_side == JoinSide::Right)
}

/// Chooses the strategy that executes `join` in `form` from size facts.
///
/// The choice is always one of [`JoinForm::strategies`]. Missing size facts
/// still yield an executable strategy: an unknown keyed build keeps the
/// reusable hash table.
pub(crate) fn choose_join_strategy(
    form: JoinForm,
    join: &JoinNode,
    input: KeyedHashJoinStrategyInputFacts,
    options: &KeyedHashJoinStrategyOptions,
) -> JoinStrategyChoice {
    match form {
        JoinForm::KeyedEqui => keyed_equi_strategy_choice(join, input, options),
        JoinForm::KeyedEquiPostFilter => JoinStrategyChoice::with_evidence(JoinStrategyEvidence::new(
            join,
            input,
            JoinStrategy::OneShotEqui,
            options,
            Some("residual_requires_post_join_filter"),
            Some("residual_requires_post_join_filter"),
        )),
        JoinForm::KeyedResidual { left_match: false } => {
            partitioned_mixed_keyed_residual_evidence(join, input, options)
                .map_or(JoinStrategyChoice::without_evidence(JoinStrategy::MixedKeyedResidual), |evidence| {
                    JoinStrategyChoice::with_evidence(evidence)
                })
        },
        JoinForm::KeyedResidual { left_match: true } => {
            JoinStrategyChoice::without_evidence(JoinStrategy::MixedKeyedResidual)
        },
        JoinForm::KeyedFilteredSemiAnti => JoinStrategyChoice::without_evidence(JoinStrategy::FilteredSemiAnti),
        JoinForm::KeyedLeftMatch => JoinStrategyChoice::without_evidence(JoinStrategy::HashLeftMatch),
        JoinForm::KeylessConditional(join_type) => {
            JoinStrategyChoice::without_evidence(JoinStrategy::KeylessConditional { join_type })
        },
        JoinForm::KeylessOuterCross => JoinStrategyChoice::without_evidence(JoinStrategy::KeylessOuterCross),
        JoinForm::ProjectedCross => JoinStrategyChoice::without_evidence(JoinStrategy::ProjectedCross),
    }
}

/// Planning-time facts for `join`: row and byte estimates from the plan's size
/// model, no observed rows, one probe, and no uniqueness measurement. The
/// bounded executor fills the observed fields before its own choice.
pub fn keyed_hash_join_strategy_input_facts_for_plan(
    plan: &QueryPlan,
    node_id: NodeId,
    join: &JoinNode,
) -> KeyedHashJoinStrategyInputFacts {
    let build_input = match join.spec.build_side {
        JoinSide::Left => join.inputs[0],
        JoinSide::Right => join.inputs[1],
    };
    KeyedHashJoinStrategyInputFacts {
        estimated_build_rows: estimated_output_rows(plan, build_input),
        observed_build_rows: ObservedBuildRows::Unobserved,
        build_side_bytes: estimated_output_bytes(plan, build_input),
        probe_side_bytes: estimated_output_bytes(plan, probe_input_for_join(join)),
        estimated_output_rows: estimated_output_rows(plan, node_id),
        estimated_output_bytes: estimated_output_bytes(plan, node_id),
        build_key_unique: None,
        probe_reuse_count: 1,
        reusable_prebuild_supported: reusable_hash_prebuild_supported_for_plan(plan, join),
    }
}

fn keyed_equi_strategy_choice(
    join: &JoinNode,
    input: KeyedHashJoinStrategyInputFacts,
    options: &KeyedHashJoinStrategyOptions,
) -> JoinStrategyChoice {
    let large_build = keyed_hash_join_build_is_large(&input, options);
    let small_build = !large_build
        && (input
            .observed_build_rows
            .rows()
            .is_some_and(|rows| rows <= options.small_reusable_hash_build_row_threshold)
            || input.estimated_build_rows.is_some_and(|rows| rows <= options.small_reusable_hash_build_row_threshold)
            || input.build_side_bytes.is_some_and(|bytes| bytes <= options.small_reusable_hash_build_bytes_threshold));
    let build_size_known = input.observed_build_rows.rows().is_some()
        || input.estimated_build_rows.is_some()
        || input.build_side_bytes.is_some();
    let large_probe =
        input.probe_side_bytes.is_some_and(|bytes| bytes >= options.large_keyed_hash_probe_bytes_threshold);
    let small_probe = !large_probe
        && input.probe_side_bytes.is_some_and(|bytes| bytes <= options.small_one_shot_probe_bytes_threshold);
    let single_use_without_artifact = join.spec.build_artifact_id.is_none() && input.probe_reuse_count <= 1;
    let one_shot_contained_left_join_build = input
        .observed_build_rows
        .rows()
        .or(input.estimated_build_rows)
        .is_some_and(|rows| rows <= options.max_small_probe_left_one_shot_build_row_threshold)
        && input
            .build_side_bytes
            .is_some_and(|bytes| bytes <= options.max_small_probe_left_one_shot_build_bytes_threshold);
    let one_shot_contained_left_join_output = input.build_key_unique == Some(true);
    let reusable_rejected_reason = if !input.reusable_prebuild_supported {
        Some("build_key_prebuild_reservation_unsupported")
    } else if large_build {
        Some("build_side_too_large")
    } else if large_probe && !small_build {
        Some("probe_side_too_large")
    } else if input.probe_side_bytes.is_none()
        && input.build_side_bytes.is_some()
        && join.spec.build_side == JoinSide::Left
        && !small_build
    {
        Some("probe_side_unestimated")
    } else if single_use_without_artifact && build_size_known && !small_build {
        Some("single_use_build_not_small")
    } else {
        None
    };
    let evidence = |strategy, reusable_rejected, partitioned_rejected| {
        JoinStrategyChoice::with_evidence(JoinStrategyEvidence::new(
            join,
            input,
            strategy,
            options,
            reusable_rejected,
            partitioned_rejected,
        ))
    };

    // A left join preserves every probe row. When the probe is small and each
    // probe row matches at most one build row (unique build key), the output is
    // bounded by the probe even though the build is not small, and only then
    // may a build above the small thresholds be joined in one shot.
    if join.spec.join_type == JoinType::Left
        && input.reusable_prebuild_supported
        && single_use_without_artifact
        && !small_build
        && small_probe
        && one_shot_contained_left_join_build
        && one_shot_contained_left_join_output
    {
        return evidence(
            JoinStrategy::OneShotEqui,
            reusable_rejected_reason,
            Some("small_preserved_probe_prefers_one_shot_left_join"),
        );
    }

    let prefer_reusable = join.spec.build_artifact_id.is_some()
        || input.probe_reuse_count > 1
        || (reusable_rejected_reason.is_none() && (!build_size_known || small_build));
    if prefer_reusable {
        return evidence(JoinStrategy::ReusableHashEqui, None, None);
    }
    if small_build && small_probe {
        return evidence(
            JoinStrategy::OneShotEqui,
            reusable_rejected_reason,
            Some("small_non_reusable_join_prefers_one_shot"),
        );
    }
    evidence(JoinStrategy::PartitionedHashEqui, reusable_rejected_reason, None)
}

/// Evidence for partitioning a keyed residual join, when its build or probe
/// side is large enough that the mixed join should run partition by partition.
fn partitioned_mixed_keyed_residual_evidence(
    join: &JoinNode,
    input: KeyedHashJoinStrategyInputFacts,
    options: &KeyedHashJoinStrategyOptions,
) -> Option<JoinStrategyEvidence> {
    let large_build = keyed_hash_join_build_is_large(&input, options);
    let large_probe =
        input.probe_side_bytes.is_some_and(|bytes| bytes >= options.large_keyed_hash_probe_bytes_threshold);
    let small_build = !large_build
        && (input
            .observed_build_rows
            .rows()
            .is_some_and(|rows| rows <= options.small_reusable_hash_build_row_threshold)
            || input.estimated_build_rows.is_some_and(|rows| rows <= options.small_reusable_hash_build_row_threshold)
            || input.build_side_bytes.is_some_and(|bytes| bytes <= options.small_reusable_hash_build_bytes_threshold));
    let build_size_known = input.observed_build_rows.rows().is_some()
        || input.estimated_build_rows.is_some()
        || input.build_side_bytes.is_some();
    if !large_build && !large_probe && (!build_size_known || small_build) {
        return None;
    }
    let reusable_rejected_reason = if !input.reusable_prebuild_supported {
        "build_key_prebuild_reservation_unsupported"
    } else if large_build {
        "build_side_too_large"
    } else if large_probe && !small_build {
        "probe_side_too_large"
    } else {
        "keyed_residual_requires_partitioned_mixed_strategy"
    };
    Some(JoinStrategyEvidence::new(
        join,
        input,
        JoinStrategy::PartitionedMixedKeyedResidual,
        options,
        Some(reusable_rejected_reason),
        None,
    ))
}

/// Whether the size evidence allows a build side at or above the large-build
/// thresholds.
///
/// Before the build side is complete, a row estimate at the threshold counts:
/// an estimate bounds the build from above and cannot rule a large build out.
/// A complete observation ignores `estimated_build_rows`, because the counted
/// rows are the build's size. Under a partial observation the evidence only
/// grows as chunks arrive, so a build large by
/// [`keyed_hash_join_observed_build_is_large`] stays large once complete.
pub fn keyed_hash_join_build_is_large(
    input: &KeyedHashJoinStrategyInputFacts,
    options: &KeyedHashJoinStrategyOptions,
) -> bool {
    let estimated_large = !input.observed_build_rows.is_complete()
        && input.estimated_build_rows.is_some_and(|rows| rows >= options.large_keyed_hash_build_row_threshold);
    estimated_large
        || input.observed_build_rows.rows().is_some_and(|rows| rows >= options.large_keyed_hash_build_row_threshold)
        || input.build_side_bytes.is_some_and(|bytes| bytes >= options.large_keyed_hash_build_bytes_threshold)
}

/// Device bytes a cuDF hash join keeps per build row beside the build input:
/// two 4-byte slots at the default load factor of 0.5, one 4-byte group offset
/// and one 4-byte row index. Repeated keys cost the same as distinct ones.
pub const HASH_JOIN_TABLE_BYTES_PER_ROW: u64 = 16;

/// Bytes a hash join keeps resident when it builds on an input of `rows` rows
/// and `bytes` device bytes: the input and its hash table. `None` on overflow.
///
/// Build-side selection compares the two inputs by this size, and the
/// partitioned hash join sizes its partitions by it, so the side chosen as
/// the build is also the one the partition count is computed for.
pub const fn hash_join_build_resident_bytes(rows: u64, bytes: u64) -> Option<u64> {
    match rows.checked_mul(HASH_JOIN_TABLE_BYTES_PER_ROW) {
        Some(table_bytes) => table_bytes.checked_add(bytes),
        None => None,
    }
}

/// Whether build rows and bytes actually counted, without any estimate, reach
/// the large-build thresholds.
pub fn keyed_hash_join_observed_build_is_large(rows: u64, bytes: u64, options: &KeyedHashJoinStrategyOptions) -> bool {
    rows >= options.large_keyed_hash_build_row_threshold || bytes >= options.large_keyed_hash_build_bytes_threshold
}

/// Whether measuring build-key uniqueness could move a keyed left join from
/// partitioning to a one-shot join: the choice is not one-shot without the
/// measurement and would be with a unique build key.
pub fn keyed_hash_join_strategy_should_probe_left_one_shot_build_key_uniqueness(
    form: JoinForm,
    join: &JoinNode,
    input: KeyedHashJoinStrategyInputFacts,
    options: &KeyedHashJoinStrategyOptions,
) -> bool {
    if form != JoinForm::KeyedEqui || join.spec.join_type != JoinType::Left || input.build_key_unique.is_some() {
        return false;
    }
    if keyed_equi_strategy_choice(join, input, options).strategy() == JoinStrategy::OneShotEqui {
        return false;
    }
    keyed_equi_strategy_choice(join, KeyedHashJoinStrategyInputFacts { build_key_unique: Some(true), ..input }, options)
        .strategy()
        == JoinStrategy::OneShotEqui
}

/// Whether a probe kernel of `strategy` pulls its probe input chunk by
/// chunk, so a frame-stream probe input stays chunked and is not concatenated
/// first.
pub(crate) fn join_probe_streams_chunks(join: &JoinNode, form: JoinForm, strategy: JoinStrategy) -> bool {
    match form {
        JoinForm::KeyedEqui | JoinForm::KeyedFilteredSemiAnti | JoinForm::KeylessOuterCross => {
            // A full join, and a left join that builds its left side, report
            // unmatched build rows only after the whole probe has been seen,
            // so they take the probe as one frame.
            match join.spec.join_type {
                JoinType::Inner | JoinType::LeftSemi | JoinType::LeftAnti { .. } | JoinType::LeftMark { .. } => true,
                JoinType::Left => join.spec.build_side == JoinSide::Right,
                JoinType::Full | JoinType::Cross => false,
            }
        },
        // A semi join's filter keeps left rows from the pairs of one probe
        // pass, so its probe arrives as one frame.
        JoinForm::KeyedEquiPostFilter => {
            strategy == JoinStrategy::OneShotEqui && join.spec.join_type == JoinType::Inner
        },
        JoinForm::KeyedResidual { left_match } => left_match && strategy == JoinStrategy::MixedKeyedResidual,
        // Each right chunk only marks left rows; the output is selected once
        // after the last chunk.
        JoinForm::KeyedLeftMatch => true,
        // Each probe row is paired with the whole build, whichever side builds.
        JoinForm::ProjectedCross => true,
        JoinForm::KeylessConditional(_) => false,
    }
}

/// The schemas of `join`'s inputs in order, or none when the plan lacks an
/// input, which leaves every residual column untyped.
pub(crate) fn join_input_schemas<'p>(plan: &'p QueryPlan, join: &JoinNode) -> Vec<&'p Schema> {
    join.inputs
        .iter()
        .map(|input| plan.node(*input).map(|node| node.output_schema().as_ref()))
        .collect::<Option<Vec<_>>>()
        .unwrap_or_default()
}

fn probe_input_for_join(join: &JoinNode) -> NodeId {
    match join.spec.build_side {
        JoinSide::Left => join.inputs[1],
        JoinSide::Right => join.inputs[0],
    }
}

/// Whether every build key column has a type the pre-build reservation
/// supports. A build input or key column the plan cannot resolve is reported as
/// supported: node validation owns that rejection, and a second one here would
/// misname the cause.
fn reusable_hash_prebuild_supported_for_plan(plan: &QueryPlan, join: &JoinNode) -> bool {
    let build_input = match join.spec.build_side {
        JoinSide::Left => join.inputs[0],
        JoinSide::Right => join.inputs[1],
    };
    let Some(input) = plan.node(build_input) else {
        return true;
    };
    let schema = input.output_schema();
    join.spec.keys.iter().all(|key| {
        let column = match join.spec.build_side {
            JoinSide::Left => &key.left,
            JoinSide::Right => &key.right,
        };
        schema
            .field_with_name(column.name())
            .map(|field| hash_join_prebuild_reservation_supported_type(field.data_type()))
            .unwrap_or(true)
    })
}

fn hash_join_prebuild_reservation_supported_type(data_type: &DataType) -> bool {
    // Flat strings use cuDF's data-dependent exact pre-build contract; only
    // structural nested keys are rejected here.
    !matches!(
        data_type,
        DataType::List(_)
            | DataType::LargeList(_)
            | DataType::FixedSizeList(_, _)
            | DataType::Struct(_)
            | DataType::Map(_, _)
            | DataType::Union(_, _)
    )
}

#[cfg(test)]
mod tests {
    use arrow::datatypes::{Field, TimeUnit};

    use super::*;
    use crate::{
        expr::{BinaryOp, CaseWhen, ColumnRef, Expr, LiteralValue},
        plan::{JoinKey, JoinOutputColumn, JoinSpec},
    };

    type Options = KeyedHashJoinStrategyOptions;

    fn single_use_join(join_type: JoinType) -> JoinNode {
        JoinNode {
            inputs: [NodeId::from_index_for_test(0), NodeId::from_index_for_test(1)],
            spec: JoinSpec::new(
                join_type,
                vec![JoinKey::new(
                    ColumnRef::input(0, "join_key", "join_key"),
                    ColumnRef::input(1, "join_key", "join_key"),
                )],
            )
            .with_output_projection(vec![
                JoinOutputColumn::left(ColumnRef::input(0, "left_value", "left_value"), "left_value"),
                JoinOutputColumn::right(ColumnRef::input(1, "right_value", "right_value"), "right_value"),
            ]),
        }
    }

    fn single_use_inner_join() -> JoinNode {
        single_use_join(JoinType::Inner)
    }

    fn single_use_inner_join_with_residual(residual: Expr) -> JoinNode {
        let mut join = single_use_inner_join();
        join.spec = join.spec.with_residual_predicate(residual);
        join
    }

    fn single_use_left_join() -> JoinNode {
        single_use_join(JoinType::Left)
    }

    fn input_facts(
        estimated_build_rows: Option<u64>,
        observed_build_rows: ObservedBuildRows,
        probe_side_bytes: Option<u64>,
    ) -> KeyedHashJoinStrategyInputFacts {
        KeyedHashJoinStrategyInputFacts {
            estimated_build_rows,
            observed_build_rows,
            build_side_bytes: Some(Options::DEFAULT_SMALL_REUSABLE_HASH_BUILD_BYTES_THRESHOLD / 2),
            probe_side_bytes,
            estimated_output_rows: None,
            estimated_output_bytes: None,
            build_key_unique: None,
            probe_reuse_count: 1,
            reusable_prebuild_supported: true,
        }
    }

    fn left_value() -> Expr {
        Expr::input_column(0, "left_value", "left_value")
    }

    fn right_value() -> Expr {
        Expr::input_column(1, "right_value", "right_value")
    }

    /// Classifies a join of `left_value` and `right_value`, both of
    /// `value_type`.
    fn classify(join: &JoinNode, value_type: DataType) -> std::result::Result<JoinForm, Rejection> {
        let left = Schema::new(vec![Field::new("left_value", value_type.clone(), true)]);
        let right = Schema::new(vec![Field::new("right_value", value_type, true)]);
        classify_join(NodeId::from_index_for_test(2), join, &[&left, &right])
    }

    fn form(join: &JoinNode) -> Option<JoinForm> {
        classify(join, DataType::Int64).ok()
    }

    fn choice(
        join: &JoinNode,
        input: KeyedHashJoinStrategyInputFacts,
        options: &KeyedHashJoinStrategyOptions,
    ) -> JoinStrategyChoice {
        choose_join_strategy(form(join).expect("test join has an operator form"), join, input, options)
    }

    fn keyed_hash_join_strategy_decision(
        join: &JoinNode,
        input: KeyedHashJoinStrategyInputFacts,
    ) -> JoinStrategyChoice {
        choice(join, input, &Options::default())
    }

    fn selected_strategy(choice: JoinStrategyChoice) -> JoinStrategy {
        choice.strategy()
    }

    #[test]
    fn known_small_probe_single_use_inner_join_stays_reusable() {
        let decision = keyed_hash_join_strategy_decision(
            &single_use_inner_join(),
            input_facts(
                Some(10),
                ObservedBuildRows::Unobserved,
                Some(Options::DEFAULT_SMALL_ONE_SHOT_PROBE_BYTES_THRESHOLD / 2),
            ),
        );

        assert_eq!(selected_strategy(decision), JoinStrategy::ReusableHashEqui);
    }

    #[test]
    fn supported_keyed_residual_inner_join_stays_on_mixed_strategy() {
        let join = single_use_inner_join_with_residual(Expr::binary(left_value(), BinaryOp::Gt, right_value()));

        assert_eq!(form(&join), Some(JoinForm::KeyedResidual { left_match: false }));
    }

    #[test]
    fn null_aware_anti_join_executes_only_on_the_filtered_strategy() {
        let mut join = single_use_join(JoinType::LeftAnti { null_aware: true });
        join.spec = join.spec.with_output_projection(vec![JoinOutputColumn::left(
            ColumnRef::input(0, "left_value", "left_value"),
            "left_value",
        )]);
        assert_eq!(form(&join), Some(JoinForm::KeyedFilteredSemiAnti));
        assert_eq!(form(&JoinNode { spec: join.spec.clone().with_build_side(JoinSide::Left), ..join }), None);

        join.spec = join.spec.with_residual_predicate(Expr::binary(left_value(), BinaryOp::Gt, right_value()));
        assert_eq!(form(&join), None);
    }

    /// Every join that evaluates its residual while matching, with the form it
    /// gets when the AST evaluates the residual.
    fn joins_evaluating_while_matching(residual: &Expr) -> Vec<(JoinNode, JoinForm)> {
        let anti = JoinType::LeftAnti { null_aware: false };
        let join = |join_type: JoinType, build_side: JoinSide, keyed: bool| {
            let mut join = single_use_join(join_type);
            join.spec.build_side = build_side;
            if !keyed {
                join.spec.keys.clear();
            }
            join.spec = join.spec.with_residual_predicate(residual.clone());
            join
        };
        let keyed = |left_match| JoinForm::KeyedResidual { left_match };
        let keyless = JoinForm::KeylessConditional;
        vec![
            (join(JoinType::Inner, JoinSide::Right, true), keyed(false)),
            (join(JoinType::LeftSemi, JoinSide::Right, true), keyed(false)),
            (join(JoinType::LeftSemi, JoinSide::Left, true), keyed(true)),
            (join(anti.clone(), JoinSide::Right, true), keyed(false)),
            (join(anti.clone(), JoinSide::Left, true), keyed(true)),
            (join(JoinType::Left, JoinSide::Right, true), keyed(false)),
            (join(JoinType::Full, JoinSide::Right, true), keyed(false)),
            (join(JoinType::Inner, JoinSide::Right, false), keyless(KeylessConditionalJoinKind::Inner)),
            (join(JoinType::Left, JoinSide::Right, false), keyless(KeylessConditionalJoinKind::Left)),
            (join(JoinType::Full, JoinSide::Right, false), keyless(KeylessConditionalJoinKind::Full)),
            (join(JoinType::LeftSemi, JoinSide::Left, false), keyless(KeylessConditionalJoinKind::LeftSemi)),
            (join(anti, JoinSide::Left, false), keyless(KeylessConditionalJoinKind::LeftAnti)),
        ]
    }

    fn interval(months: i32, days: i32, nanoseconds: i64) -> Expr {
        Expr::literal(LiteralValue::IntervalMonthDayNano { months, days, nanoseconds })
    }

    #[test]
    fn residual_the_ast_evaluates_runs_while_matching_in_every_join() {
        let compare = |op| Expr::binary(left_value(), op, right_value());
        let next_day = Expr::binary(right_value(), BinaryOp::Add, interval(0, 1, 0));
        for (value_type, residual) in [
            (DataType::Int8, compare(BinaryOp::Lt)),
            (DataType::Float64, compare(BinaryOp::Lt)),
            (DataType::Int32, Expr::is_distinct_from(left_value(), right_value())),
            (DataType::Utf8, Expr::is_not_distinct_from(left_value(), right_value())),
            (DataType::Boolean, Expr::is_distinct_from(left_value(), right_value())),
            (DataType::Date32, Expr::is_not_distinct_from(left_value(), right_value())),
            (DataType::Decimal128(12, 2), Expr::is_distinct_from(left_value(), right_value())),
            (DataType::Float32, Expr::is_distinct_from(left_value(), right_value())),
            (DataType::Float64, Expr::is_not_distinct_from(left_value(), right_value())),
            (DataType::Int32, Expr::binary(compare(BinaryOp::Multiply), BinaryOp::Gt, right_value())),
            (
                DataType::Date32,
                Expr::binary(
                    Expr::is_distinct_from(left_value(), right_value()),
                    BinaryOp::And,
                    Expr::binary(left_value(), BinaryOp::Lt, next_day),
                ),
            ),
        ] {
            for (join, expected) in joins_evaluating_while_matching(&residual) {
                assert_eq!(
                    classify(&join, value_type.clone()).map_err(|rejection| rejection.facts),
                    Ok(expected),
                    "{residual} over {value_type}"
                );
            }
        }
    }

    /// The refused part decides the form of the whole residual, whatever stands
    /// beside it. Only an inner join and a semi join that builds its right side
    /// can filter the matched pairs instead.
    #[test]
    fn residual_the_ast_refuses_filters_matched_pairs_or_rejects_the_join() {
        let arithmetic = |op| Expr::binary(left_value(), op, right_value());
        let offset = |interval| Expr::binary(right_value(), BinaryOp::Add, interval);
        let decimal = DataType::Decimal128(12, 2);
        let micros = DataType::Timestamp(TimeUnit::Microsecond, None);
        let arithmetic_type = "join_residual_arithmetic_type_not_supported";
        let date_comparison = "join_residual_interval_requires_a_date_comparison";
        for (value_type, refused, comparison, rule) in [
            (decimal, arithmetic(BinaryOp::Add), true, arithmetic_type),
            (DataType::Int8, arithmetic(BinaryOp::Add), true, arithmetic_type),
            (DataType::UInt16, arithmetic(BinaryOp::BitwiseAnd), true, arithmetic_type),
            (DataType::Int64, arithmetic(BinaryOp::Divide), true, "join_residual_integer_division_not_supported"),
            (DataType::Int64, arithmetic(BinaryOp::Modulo), true, "join_residual_operator_not_supported"),
            (DataType::Float64, arithmetic(BinaryOp::Power), true, "join_residual_power_not_supported"),
            (
                DataType::Boolean,
                Expr::literal(LiteralValue::Null(DataType::Boolean)),
                false,
                "join_residual_null_literal_not_supported",
            ),
            (DataType::Date32, offset(interval(1, 0, 0)), true, date_comparison),
            (DataType::Date32, offset(interval(0, 0, 1)), true, date_comparison),
            (DataType::Date32, offset(interval(0, i32::MIN, 0)), true, date_comparison),
            (micros, offset(interval(0, 1, 0)), true, date_comparison),
            (
                DataType::Date32,
                Expr::is_distinct_from(left_value(), offset(interval(0, 1, 0))),
                false,
                "join_residual_null_aware_comparison_takes_no_interval_arithmetic",
            ),
        ] {
            let predicate =
                if comparison { Expr::binary(left_value(), BinaryOp::Lt, refused.clone()) } else { refused.clone() };
            let residual = Expr::binary(Expr::is_null(left_value()), BinaryOp::Or, predicate.clone());
            for (index, (join, _)) in joins_evaluating_while_matching(&residual).into_iter().enumerate() {
                let form = classify(&join, value_type.clone());
                if index < 2 {
                    assert_eq!(form.ok(), Some(JoinForm::KeyedEquiPostFilter), "{residual} over {value_type}");
                    continue;
                }
                let rejection = form.expect_err("the join has no filter over matched pairs");
                assert_eq!(rejection.reason, Reason::UnsupportedJoinResidualExpressionCapability);
                assert_eq!(rejection.facts["rule"], rule, "{residual} over {value_type}");
                assert!(
                    [refused.to_string(), predicate.to_string()].contains(&rejection.facts["expression"]),
                    "{residual}: {rejection:?}"
                );
            }
        }
    }

    /// Each level of `(l + 1) - ((r + 1) - ...)` holds one more result. The
    /// limits are those of the kernels each join launches.
    #[test]
    fn residual_that_needs_more_results_than_the_kernel_holds_is_refused() {
        let nested = |intermediates: usize| {
            let one = || Expr::literal(LiteralValue::Int64(1));
            let difference = (1..intermediates).fold(
                Expr::binary(left_value(), BinaryOp::Subtract, right_value()),
                |inner, level| {
                    let value = if level % 2 == 0 { left_value() } else { right_value() };
                    Expr::binary(Expr::binary(value, BinaryOp::Add, one()), BinaryOp::Subtract, inner)
                },
            );
            Expr::binary(difference, BinaryOp::Gt, one())
        };
        for (join, form) in joins_evaluating_while_matching(&nested(1)) {
            let limit = match (&join.spec.join_type, join.spec.keys.is_empty()) {
                (_, true) => 21,
                (JoinType::Full, false) => usize::MAX,
                _ => 24,
            };
            let holding = |intermediates| {
                let mut join = join.clone();
                join.spec = join.spec.with_residual_predicate(nested(intermediates));
                classify(&join, DataType::Int64)
            };
            assert_eq!(holding(limit.min(100)).ok(), Some(form), "{join:?}");
            if limit == usize::MAX {
                continue;
            }
            match holding(limit + 1) {
                Ok(form) => {
                    assert_eq!(form, JoinForm::KeyedEquiPostFilter, "{join:?}");
                    assert!(keyed_join_filters_matched_pairs(&join.spec.join_type, join.spec.build_side));
                },
                Err(rejection) => {
                    assert!(
                        join.spec.keys.is_empty()
                            || !keyed_join_filters_matched_pairs(&join.spec.join_type, join.spec.build_side)
                    );
                    assert_eq!(rejection.reason, Reason::UnsupportedJoinResidualExpressionCapability);
                    assert_eq!(rejection.facts["rule"], "join_residual_nesting_exceeds_kernel_memory");
                },
            }
        }
    }

    #[test]
    fn post_filter_only_keyed_residual_inner_join_uses_one_shot_filter_path() {
        let join = single_use_inner_join_with_residual(Expr::case(
            vec![CaseWhen::new(Expr::is_null(left_value()), right_value())],
            left_value(),
        ));
        let decision = keyed_hash_join_strategy_decision(
            &join,
            input_facts(
                Some(10),
                ObservedBuildRows::Unobserved,
                Some(Options::DEFAULT_SMALL_ONE_SHOT_PROBE_BYTES_THRESHOLD / 2),
            ),
        );

        assert_eq!(form(&join), Some(JoinForm::KeyedEquiPostFilter));
        assert_eq!(selected_strategy(decision), JoinStrategy::OneShotEqui);
    }

    #[test]
    fn a_cross_join_streams_its_probe_with_either_build_side() {
        for build_side in [JoinSide::Left, JoinSide::Right] {
            let mut cross = single_use_join(JoinType::Cross);
            cross.spec.keys.clear();
            cross.spec.build_side = build_side;
            assert_eq!(form(&cross), Some(JoinForm::ProjectedCross));
            assert!(join_probe_streams_chunks(&cross, JoinForm::ProjectedCross, JoinStrategy::ProjectedCross));
        }
        let mut full = single_use_join(JoinType::Full);
        full.spec.keys.clear();
        let full_form = form(&full).expect("a keyless full join is admitted");
        assert!(!join_probe_streams_chunks(&full, full_form, JoinStrategy::KeylessOuterCross));
    }

    #[test]
    fn residual_casts_the_ast_cannot_check_filter_matched_pairs_of_inner_and_right_building_semi_joins() {
        let decimal = DataType::Decimal128(30, 15);
        let checked =
            Expr::binary(Expr::cast(left_value(), decimal.clone()), BinaryOp::Gt, Expr::cast(right_value(), decimal));
        let with_residual = |join_type: JoinType, build_side: JoinSide, residual: Expr| {
            let mut join = single_use_join(join_type);
            join.spec.build_side = build_side;
            join.spec = join.spec.with_residual_predicate(residual);
            join
        };

        let inner = with_residual(JoinType::Inner, JoinSide::Right, checked.clone());
        assert_eq!(form(&inner), Some(JoinForm::KeyedEquiPostFilter));
        assert!(join_probe_streams_chunks(&inner, JoinForm::KeyedEquiPostFilter, JoinStrategy::OneShotEqui));

        let semi = with_residual(JoinType::LeftSemi, JoinSide::Right, checked.clone());
        assert_eq!(form(&semi), Some(JoinForm::KeyedEquiPostFilter));
        assert!(
            !join_probe_streams_chunks(&semi, JoinForm::KeyedEquiPostFilter, JoinStrategy::OneShotEqui),
            "the semi join keeps left rows from the pairs of one probe pass"
        );

        for join in [
            with_residual(JoinType::LeftSemi, JoinSide::Left, checked.clone()),
            with_residual(JoinType::LeftAnti { null_aware: false }, JoinSide::Right, checked.clone()),
            with_residual(JoinType::Left, JoinSide::Right, checked),
        ] {
            let rejection = classify(&join, DataType::Int64).unwrap_err();
            assert_eq!(
                rejection.reason,
                Reason::UnsupportedJoinResidualExpressionCapability,
                "{} building {}",
                join.spec.join_type,
                join.spec.build_side
            );
        }

        // The AST casts to its targets without range checks, so whether the
        // residual filters matched pairs depends on whether the cast can fail.
        let left = Schema::new(vec![
            Field::new("int_value", DataType::Int32, true),
            Field::new("float_value", DataType::Float64, true),
        ]);
        let right = Schema::new(vec![Field::new("right_value", DataType::Int64, true)]);
        let ast_target_cast = |column: &str| {
            Expr::binary(
                Expr::cast(Expr::input_column(0, column, column), DataType::Int64),
                BinaryOp::Gt,
                Expr::input_column(1, "right_value", "right_value"),
            )
        };
        let semi = with_residual(JoinType::LeftSemi, JoinSide::Right, ast_target_cast("int_value"));
        assert_eq!(
            classify_join(NodeId::from_index_for_test(2), &semi, &[&left, &right]).ok(),
            Some(JoinForm::KeyedResidual { left_match: false })
        );
        let semi = with_residual(JoinType::LeftSemi, JoinSide::Right, ast_target_cast("float_value"));
        assert_eq!(
            classify_join(NodeId::from_index_for_test(2), &semi, &[&left, &right]).ok(),
            Some(JoinForm::KeyedEquiPostFilter)
        );
    }

    #[test]
    fn unknown_probe_medium_single_use_inner_join_stays_reusable() {
        let decision = keyed_hash_join_strategy_decision(
            &single_use_inner_join(),
            input_facts(
                Some(Options::DEFAULT_SMALL_REUSABLE_HASH_BUILD_ROW_THRESHOLD / 2),
                ObservedBuildRows::Unobserved,
                None,
            ),
        );

        assert_eq!(selected_strategy(decision), JoinStrategy::ReusableHashEqui);
    }

    #[test]
    fn unknown_probe_tiny_estimated_build_stays_reusable() {
        let decision = keyed_hash_join_strategy_decision(
            &single_use_inner_join(),
            input_facts(Some(10), ObservedBuildRows::Unobserved, None),
        );

        assert_eq!(selected_strategy(decision), JoinStrategy::ReusableHashEqui);
    }

    // Plan estimates bound a build from above. A filter the size model cannot
    // narrow, such as a LIKE over a large dimension, leaves a large estimate on
    // a build that materializes small; only the complete count decides.
    #[test]
    fn complete_build_observation_overrides_a_large_estimate_and_a_partial_one_does_not() {
        let observed = |observed_build_rows| KeyedHashJoinStrategyInputFacts {
            build_side_bytes: Some(40 * 1024 * 1024),
            ..input_facts(Some(100_000_000), observed_build_rows, Some(1024))
        };

        let complete = keyed_hash_join_strategy_decision(
            &single_use_inner_join(),
            observed(ObservedBuildRows::Complete(5_000_000)),
        );
        assert_eq!(selected_strategy(complete), JoinStrategy::ReusableHashEqui);

        let partial = keyed_hash_join_strategy_decision(
            &single_use_inner_join(),
            observed(ObservedBuildRows::Partial(5_000_000)),
        );
        assert_eq!(
            partial.evidence().map(|evidence| evidence.facts()["reusable_hash_join_rejected_reason"].clone()),
            Some("build_side_too_large".to_string())
        );
        assert_eq!(selected_strategy(partial), JoinStrategy::PartitionedHashEqui);
    }

    #[test]
    fn unknown_probe_tiny_observed_without_estimate_stays_reusable() {
        let decision = keyed_hash_join_strategy_decision(
            &single_use_inner_join(),
            input_facts(None, ObservedBuildRows::Complete(31), None),
        );

        assert_eq!(selected_strategy(decision), JoinStrategy::ReusableHashEqui);
    }

    #[test]
    fn unknown_probe_medium_observed_without_estimate_stays_reusable() {
        let decision = keyed_hash_join_strategy_decision(
            &single_use_inner_join(),
            input_facts(
                None,
                ObservedBuildRows::Complete(Options::DEFAULT_SMALL_REUSABLE_HASH_BUILD_ROW_THRESHOLD / 2),
                None,
            ),
        );

        assert_eq!(selected_strategy(decision), JoinStrategy::ReusableHashEqui);
    }

    #[test]
    fn keyed_hash_join_strategy_options_change_selection_and_reported_thresholds() {
        let join = single_use_inner_join();
        let input = KeyedHashJoinStrategyInputFacts {
            estimated_build_rows: Some(10),
            observed_build_rows: ObservedBuildRows::Unobserved,
            build_side_bytes: Some(Options::DEFAULT_SMALL_REUSABLE_HASH_BUILD_BYTES_THRESHOLD * 2),
            probe_side_bytes: Some(Options::DEFAULT_SMALL_ONE_SHOT_PROBE_BYTES_THRESHOLD / 2),
            estimated_output_rows: None,
            estimated_output_bytes: None,
            build_key_unique: None,
            probe_reuse_count: 1,
            reusable_prebuild_supported: true,
        };
        let options = KeyedHashJoinStrategyOptions::default()
            .with_small_reusable_hash_build_row_threshold(5)
            .with_small_reusable_hash_build_bytes_threshold(1024);

        assert_eq!(selected_strategy(keyed_hash_join_strategy_decision(&join, input)), JoinStrategy::ReusableHashEqui);
        let decision = choice(&join, input, &options);
        let facts = decision.evidence().expect("a keyed choice carries its evidence").facts();

        assert_eq!(selected_strategy(decision), JoinStrategy::PartitionedHashEqui);
        assert_eq!(facts.get("small_reusable_hash_build_row_threshold"), Some(&"5".to_string()));
        assert_eq!(facts.get("small_reusable_hash_build_bytes_threshold"), Some(&"1024".to_string()));
    }

    #[test]
    fn keyed_hash_join_strategy_options_accept_zero_threshold_overrides() {
        KeyedHashJoinStrategyOptions::default().with_large_keyed_hash_build_row_threshold(0).validate().unwrap();
        KeyedHashJoinStrategyOptions::default().with_large_keyed_hash_build_bytes_threshold(0).validate().unwrap();
        KeyedHashJoinStrategyOptions::default().with_large_keyed_hash_probe_bytes_threshold(0).validate().unwrap();
        KeyedHashJoinStrategyOptions::default().with_small_reusable_hash_build_row_threshold(0).validate().unwrap();
        KeyedHashJoinStrategyOptions::default().with_small_reusable_hash_build_bytes_threshold(0).validate().unwrap();
        KeyedHashJoinStrategyOptions::default().with_small_one_shot_probe_bytes_threshold(0).validate().unwrap();
    }

    #[test]
    fn left_join_with_small_probe_unique_build_and_contained_large_build_prefers_one_shot() {
        let decision = keyed_hash_join_strategy_decision(
            &single_use_left_join(),
            KeyedHashJoinStrategyInputFacts {
                estimated_build_rows: Some(Options::DEFAULT_MAX_SMALL_PROBE_LEFT_ONE_SHOT_BUILD_ROW_THRESHOLD),
                observed_build_rows: ObservedBuildRows::Unobserved,
                build_side_bytes: Some(Options::DEFAULT_MAX_SMALL_PROBE_LEFT_ONE_SHOT_BUILD_BYTES_THRESHOLD),
                probe_side_bytes: Some(Options::DEFAULT_SMALL_ONE_SHOT_PROBE_BYTES_THRESHOLD / 2),
                estimated_output_rows: None,
                estimated_output_bytes: None,
                build_key_unique: Some(true),
                probe_reuse_count: 1,
                reusable_prebuild_supported: true,
            },
        );

        assert_eq!(selected_strategy(decision), JoinStrategy::OneShotEqui);
    }

    #[test]
    fn left_join_with_small_probe_and_small_build_stays_reusable() {
        let decision = keyed_hash_join_strategy_decision(
            &single_use_left_join(),
            KeyedHashJoinStrategyInputFacts {
                estimated_build_rows: Some(10),
                observed_build_rows: ObservedBuildRows::Unobserved,
                build_side_bytes: Some(1024),
                probe_side_bytes: Some(Options::DEFAULT_SMALL_ONE_SHOT_PROBE_BYTES_THRESHOLD / 2),
                estimated_output_rows: None,
                estimated_output_bytes: None,
                build_key_unique: Some(true),
                probe_reuse_count: 1,
                reusable_prebuild_supported: true,
            },
        );

        assert_eq!(selected_strategy(decision), JoinStrategy::ReusableHashEqui);
    }

    #[test]
    fn left_join_with_small_probe_and_uncontained_large_build_stays_partitioned() {
        let decision = keyed_hash_join_strategy_decision(
            &single_use_left_join(),
            KeyedHashJoinStrategyInputFacts {
                estimated_build_rows: Some(Options::DEFAULT_MAX_SMALL_PROBE_LEFT_ONE_SHOT_BUILD_ROW_THRESHOLD + 1),
                observed_build_rows: ObservedBuildRows::Unobserved,
                build_side_bytes: Some(Options::DEFAULT_MAX_SMALL_PROBE_LEFT_ONE_SHOT_BUILD_BYTES_THRESHOLD + 1),
                probe_side_bytes: Some(Options::DEFAULT_SMALL_ONE_SHOT_PROBE_BYTES_THRESHOLD / 2),
                estimated_output_rows: None,
                estimated_output_bytes: None,
                build_key_unique: Some(true),
                probe_reuse_count: 1,
                reusable_prebuild_supported: true,
            },
        );

        assert_eq!(selected_strategy(decision), JoinStrategy::PartitionedHashEqui);
    }

    #[test]
    fn left_join_with_small_probe_and_no_output_containment_evidence_stays_partitioned() {
        let decision = keyed_hash_join_strategy_decision(
            &single_use_left_join(),
            KeyedHashJoinStrategyInputFacts {
                estimated_build_rows: Some(Options::DEFAULT_MAX_SMALL_PROBE_LEFT_ONE_SHOT_BUILD_ROW_THRESHOLD),
                observed_build_rows: ObservedBuildRows::Unobserved,
                build_side_bytes: Some(Options::DEFAULT_MAX_SMALL_PROBE_LEFT_ONE_SHOT_BUILD_BYTES_THRESHOLD),
                probe_side_bytes: Some(Options::DEFAULT_SMALL_ONE_SHOT_PROBE_BYTES_THRESHOLD / 2),
                estimated_output_rows: None,
                estimated_output_bytes: None,
                build_key_unique: None,
                probe_reuse_count: 1,
                reusable_prebuild_supported: true,
            },
        );

        assert_eq!(selected_strategy(decision), JoinStrategy::PartitionedHashEqui);
    }

    #[test]
    fn left_join_with_small_probe_and_contained_build_requests_uniqueness_probe() {
        assert!(keyed_hash_join_strategy_should_probe_left_one_shot_build_key_uniqueness(
            JoinForm::KeyedEqui,
            &single_use_left_join(),
            KeyedHashJoinStrategyInputFacts {
                estimated_build_rows: Some(Options::DEFAULT_MAX_SMALL_PROBE_LEFT_ONE_SHOT_BUILD_ROW_THRESHOLD),
                observed_build_rows: ObservedBuildRows::Unobserved,
                build_side_bytes: Some(Options::DEFAULT_MAX_SMALL_PROBE_LEFT_ONE_SHOT_BUILD_BYTES_THRESHOLD),
                probe_side_bytes: Some(Options::DEFAULT_SMALL_ONE_SHOT_PROBE_BYTES_THRESHOLD / 2),
                estimated_output_rows: None,
                estimated_output_bytes: None,
                build_key_unique: None,
                probe_reuse_count: 1,
                reusable_prebuild_supported: true,
            },
            &Options::default(),
        ));
    }

    #[test]
    fn left_join_with_small_probe_and_contained_output_estimate_without_exact_proof_stays_partitioned() {
        let decision = keyed_hash_join_strategy_decision(
            &single_use_left_join(),
            KeyedHashJoinStrategyInputFacts {
                estimated_build_rows: Some(Options::DEFAULT_MAX_SMALL_PROBE_LEFT_ONE_SHOT_BUILD_ROW_THRESHOLD),
                observed_build_rows: ObservedBuildRows::Unobserved,
                build_side_bytes: Some(Options::DEFAULT_MAX_SMALL_PROBE_LEFT_ONE_SHOT_BUILD_BYTES_THRESHOLD),
                probe_side_bytes: Some(Options::DEFAULT_SMALL_ONE_SHOT_PROBE_BYTES_THRESHOLD / 2),
                estimated_output_rows: Some(1),
                estimated_output_bytes: Some(1024),
                build_key_unique: None,
                probe_reuse_count: 1,
                reusable_prebuild_supported: true,
            },
        );

        assert_eq!(selected_strategy(decision), JoinStrategy::PartitionedHashEqui);
    }
}
