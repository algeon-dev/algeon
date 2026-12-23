//! Add GPU execution and SQL functions to a DataFusion session.
//!
//! | Starting point | Method |
//! | --- | --- |
//! | Relational SQL | [`GpuBackend::session`](crate::GpuBackend::session) |
//! | Add cuGraph, cuVS or cuML | [`GpuBackend::session_builder`](crate::GpuBackend::session_builder) |
//! | Existing DataFusion builder | [`GpuBackend::install_on`](crate::GpuBackend::install_on), then [`AlgeonSessionStateBuilderExt`] for optional functions |
//!
//! Registering a family adds SQL functions, metadata and physical planning.
//! Repeating the same registration has no effect. Conflicting settings
//! return a setup error. Installation preserves your `RuntimeEnv`. For large
//! Parquet footers, see [`RECOMMENDED_METADATA_CACHE_LIMIT_BYTES`].
//!
//! ## Custom optimizer rules
//!
//! Add your rules before installing Algeon so the final native rewrite
//! checks their output for CPU operators. The count-only probe runs before
//! DataFusion's aggregate statistics rule. Rules added after installation
//! run after the native rewrite. DataFusion checks the plan after all rules.

use std::sync::Arc;

#[cfg(feature = "cugraph")]
use datafusion::execution::SessionState;
use datafusion::{
    catalog::Session,
    common::{DataFusionError, Result as DataFusionResult, config::ConfigOptions},
    execution::SessionStateBuilder,
    logical_expr::planner::RelationPlanner,
    physical_optimizer::{PhysicalOptimizerRule, optimizer::PhysicalOptimizer},
    physical_planner::ExtensionPlanner,
    prelude::SessionContext,
};
use query_runtime::runtime::GpuFunctionMetrics;

pub use crate::gpu_query_planner::AlgeonQueryPlanner;
#[cfg(feature = "cugraph")]
use crate::planner::native::InputPlanningSink;
use crate::{
    cugraph_sql::{CugraphExtensionPlanner, CugraphGpuFunctionFamily, CugraphSqlConfig, cugraph_relation_planner},
    cuml_sql::{
        CumlExtensionPlanner, CumlGpuFunctionFamily, CumlModelStore, CumlSqlConfig, cuml_relation_planner_with_store,
    },
    cuvs_sql::{CuvsExtensionPlanner, CuvsGpuFunctionFamily, cuvs_relation_planner},
    error::{Error, ErrorCode, QueryResult},
    gpu_coverage::gpu_coverage_table_function,
    gpu_functions::{GpuFunctionAvailability, GpuFunctionCatalog, GpuFunctionFamily, install_gpu_function_family},
    native_exec::NativeExecutionConfig,
    planner::{AlgeonNativePhysicalOptimizerRule, GpuExecutionMode, NativeOptimizerConfig, native::Invocation},
};

/// Public name and deduplication key for the final native rewrite rule.
pub const ALGEON_NATIVE_PHYSICAL_OPTIMIZER_RULE_NAME: &str = "algeon_datafusion_native";
/// Public name and deduplication key for the count-only native probe rule.
pub const ALGEON_NATIVE_COUNT_ONLY_PHYSICAL_OPTIMIZER_RULE_NAME: &str = "algeon_datafusion_native_count_only";
/// File metadata cache size used by the Flight SQL server and benchmarks (1 GiB).
///
/// DataFusion caches decoded Parquet footers in host memory. A footer
/// larger than the cache must be decoded again on each planning pass.
/// For large files, set the limit on your
/// [`RuntimeEnvBuilder`](datafusion::execution::runtime_env::RuntimeEnvBuilder::with_metadata_cache_limit)
/// before calling [`GpuBackend::install_on`](crate::GpuBackend::install_on).
pub const RECOMMENDED_METADATA_CACHE_LIMIT_BYTES: usize = 1024 * 1024 * 1024;
const DATAFUSION_AGGREGATE_STATISTICS_RULE_NAME: &str = "aggregate_statistics";
#[cfg(feature = "cugraph")]
const DATAFUSION_POST_OPTIMIZATION_FILTER_PUSHDOWN_RULE_NAME: &str = "FilterPushdown(Post)";

type PhysicalOptimizerRules = Vec<Arc<dyn PhysicalOptimizerRule + Send + Sync>>;

/// A backend-installed session with opt-in SQL families. Start with
/// [`GpuBackend::session_builder`](crate::GpuBackend::session_builder).
/// Registration runs in call order. The first error stops registration and
/// is returned by [`Self::build`]. Keep the backend alive while using the session.
#[must_use = "call build() to get the session or the first installation error"]
pub struct SessionBuilder(pub(crate) DataFusionResult<SessionStateBuilder>);

impl SessionBuilder {
    /// Registers graph functions. Execution requires the `cugraph` feature.
    /// Changing graph defaults on a second registration fails at [`Self::build`].
    pub fn with_cugraph_sql(self, config: CugraphSqlConfig) -> Self {
        Self(self.0.and_then(|builder| builder.try_with_cugraph_sql(config)))
    }

    /// Registers vector SQL. Execution requires the `cuvs` feature.
    pub fn with_cuvs_sql(self) -> Self {
        Self(self.0.and_then(SessionStateBuilder::try_with_cuvs_sql))
    }

    /// Registers machine learning functions. Execution requires the `cuml`
    /// feature. Set the model root to an existing directory for
    /// `cuml_forest_predict`. [`CumlSqlConfig::default`] leaves it unset.
    pub fn with_cuml_sql(self, config: CumlSqlConfig) -> Self {
        Self(self.0.and_then(|builder| builder.try_with_cuml_sql(config)))
    }

    /// Creates the context or returns the first setup failure. Setup runs
    /// outside a query attempt, so a failure has no report.
    pub fn build(self) -> QueryResult<SessionContext> {
        Ok(SessionContext::new_with_state(self.0?.build()))
    }
}

/// Extension methods for adding native GPU planning to a DataFusion session.
pub trait AlgeonSessionStateBuilderExt {
    /// Installs the optimizer and coverage function for planning tests.
    ///
    /// This replaces existing Algeon rules. It preserves any backend binding
    /// in [`GpuBackend::optimizer_config`](crate::GpuBackend::optimizer_config).
    /// For GPU execution, use [`GpuBackend::install_on`](crate::GpuBackend::install_on)
    /// to bind the session to a backend.
    ///
    /// Except in `FunctionsOnly`, installation sets
    /// `datafusion.optimizer.enable_physical_uncorrelated_scalar_subquery`
    /// to `false` so DataFusion rewrites uncorrelated scalar subqueries as
    /// joins. `NativeRequired` also sets `target_partitions` to one. Calling
    /// `with_config` afterward replaces these settings.
    fn with_algeon_native(self, config: NativeOptimizerConfig) -> Self;

    /// Registers cuVS functions and their planner. If you need additional
    /// extension planners, compose them with [`AlgeonQueryPlanner`]. An
    /// existing opaque query planner causes registration to fail.
    fn try_with_cuvs_sql(self) -> DataFusionResult<Self>
    where Self: Sized;

    /// Registers cuML functions. Use [`CumlSqlConfig::default`] unless
    /// you need a model store for `cuml_forest_predict`.
    /// A configured root must be an existing directory. Registration fails
    /// for an opaque query planner or a change to a registered model-store
    /// setting. Repeating the same settings has no effect. Model cache lookups
    /// are counted in the metrics of the backend bound to the builder at this
    /// call, so call [`GpuBackend::install_on`](crate::GpuBackend::install_on)
    /// first.
    fn try_with_cuml_sql(self, config: CumlSqlConfig) -> DataFusionResult<Self>
    where Self: Sized;

    /// Registers cuGraph with the supplied graph defaults. Repeating the
    /// same settings has no effect. Conflicting function definitions or
    /// graph defaults return a setup error.
    fn try_with_cugraph_sql(self, config: CugraphSqlConfig) -> DataFusionResult<Self>
    where Self: Sized;
}

impl AlgeonSessionStateBuilderExt for SessionStateBuilder {
    fn with_algeon_native(mut self, config: NativeOptimizerConfig) -> Self {
        install_gpu_coverage_table_function(&mut self);
        apply_algeon_option_overrides(
            self.config().get_or_insert_with(Default::default).options_mut(),
            config.execution_mode(),
        );
        if self.query_planner().is_none() {
            self = self.with_query_planner(Arc::new(AlgeonQueryPlanner::default()));
        }
        let mut rules = take_physical_optimizer_rules(&mut self);
        install_algeon_native_rules(&mut rules, Arc::new(AlgeonNativePhysicalOptimizerRule::new(config)));
        self.with_physical_optimizer_rules(rules)
    }

    fn try_with_cuvs_sql(self) -> DataFusionResult<Self> {
        let availability = GpuFunctionAvailability::of_build_feature(cfg!(feature = "cuvs"));
        install_gpu_sql_family(
            self,
            GpuSqlFamilyInstall {
                family_id: "cuvs",
                display_name: "cuVS",
                install_operation: "algeon_datafusion.cuvs_sql.install",
                extension_planner: Arc::new(CuvsExtensionPlanner),
                relation_planner: cuvs_relation_planner(),
                gpu_family: Arc::new(CuvsGpuFunctionFamily::new(availability)),
            },
        )
    }

    fn try_with_cuml_sql(self, config: CumlSqlConfig) -> DataFusionResult<Self> {
        let availability = GpuFunctionAvailability::of_build_feature(cfg!(feature = "cuml"));
        let mut builder = self;
        let metrics = builder_function_metrics(&mut builder);
        let model_store =
            config.model_store.map(|store| CumlModelStore::try_new(store, metrics)).transpose()?.map(Arc::new);
        install_gpu_sql_family(
            builder,
            GpuSqlFamilyInstall {
                family_id: "cuml",
                display_name: "cuML",
                install_operation: "algeon_datafusion.cuml_sql.install",
                extension_planner: Arc::new(CumlExtensionPlanner),
                relation_planner: cuml_relation_planner_with_store(model_store.clone()),
                gpu_family: Arc::new(CumlGpuFunctionFamily::new(availability, model_store)),
            },
        )
    }

    fn try_with_cugraph_sql(self, config: CugraphSqlConfig) -> DataFusionResult<Self> {
        install_gpu_sql_family(
            self,
            GpuSqlFamilyInstall {
                family_id: "cugraph",
                display_name: "cuGraph",
                install_operation: "algeon_datafusion.cugraph_sql.install",
                extension_planner: Arc::new(CugraphExtensionPlanner::new(config.host_boundary_config)),
                relation_planner: cugraph_relation_planner(config.clone()),
                gpu_family: Arc::new(CugraphGpuFunctionFamily::new(config)),
            },
        )
    }
}

/// Sets the DataFusion options an Algeon session overrides for `mode`:
/// physical scalar subqueries are off whenever relational SQL is lowered, and
/// under [`GpuExecutionMode::NativeRequired`] `target_partitions` is 1,
/// replacing any value the caller set.
///
/// [`AlgeonSessionStateBuilderExt::with_algeon_native`] applies these settings
/// to the session configuration. Standalone DataFusion contexts that model
/// plans lowered by Algeon apply them to ensure matching physical shapes.
#[doc(hidden)]
pub fn apply_algeon_option_overrides(options: &mut ConfigOptions, mode: GpuExecutionMode) {
    // DataFusion plans an uncorrelated scalar subquery as a
    // `ScalarSubqueryExec` by default, which native lowering has no
    // counterpart for. Disabling it makes DataFusion rewrite the subquery
    // into a join with its one-row aggregate, a shape native lowering covers.
    if mode.rewrites_relational_plans() {
        options.optimizer.enable_physical_uncorrelated_scalar_subquery = false;
    }
    // When no operator may run on the CPU, DataFusion's partition parallelism
    // has nothing to run, and native execution chunks its inputs on its own.
    // The shapes DataFusion plans for several partitions are ones native
    // lowering does not reproduce: a limit per partition, partial and final
    // stages of an aggregate such as MEDIAN, and a merge of sorted partitions.
    // A declared scan ordering also survives only from one file group.
    if mode.rejects_datafusion_cpu() {
        options.execution.target_partitions = 1;
    }
}

struct GpuSqlFamilyInstall {
    family_id: &'static str,
    display_name: &'static str,
    install_operation: &'static str,
    extension_planner: Arc<dyn ExtensionPlanner + Send + Sync>,
    relation_planner: Arc<dyn RelationPlanner>,
    gpu_family: Arc<dyn GpuFunctionFamily>,
}

fn install_gpu_sql_family(
    mut builder: SessionStateBuilder,
    family: GpuSqlFamilyInstall,
) -> DataFusionResult<SessionStateBuilder> {
    let family_was_installed = builder
        .config()
        .as_ref()
        .and_then(|config| config.get_extension::<GpuFunctionCatalog>())
        .is_some_and(|catalog| catalog.contains_family(family.family_id));
    install_gpu_function_family(&mut builder, family.gpu_family)?;

    let planner_conflict = || {
        DataFusionError::from(
            Error::new(
                ErrorCode::InvalidRequest,
                family.install_operation,
                format!("cannot install {} SQL over an existing query planner", family.display_name),
            )
            .with_log_safe_fact("reason", "query_planner_conflict"),
        )
    };
    let query_planner = match builder.query_planner().as_ref() {
        None => AlgeonQueryPlanner::default(),
        Some(planner) => (planner.as_ref() as &dyn std::any::Any)
            .downcast_ref::<AlgeonQueryPlanner>()
            .cloned()
            .ok_or_else(planner_conflict)?,
    };
    if family_was_installed {
        let has_relation_planner = query_planner.family_relation_planner(family.family_id).is_some_and(|installed| {
            builder.relation_planners().as_ref().is_some_and(|relation_planners| {
                relation_planners.iter().any(|planner| Arc::ptr_eq(planner, installed))
            })
        });
        if !query_planner.contains_family(family.family_id) || !has_relation_planner {
            return Err(Error::new(
                ErrorCode::InvalidRequest,
                family.install_operation,
                format!(
                    "inconsistent {} SQL installation: catalog contains the {} family but its planners are missing",
                    family.display_name, family.display_name
                ),
            )
            .with_log_safe_fact("reason", "inconsistent_installation")
            .into());
        }
        return Ok(builder);
    }
    let query_planner =
        query_planner.with_family(family.family_id, family.extension_planner, Arc::clone(&family.relation_planner));
    builder.relation_planners().get_or_insert_with(Vec::new).insert(0, family.relation_planner);
    Ok(builder.with_query_planner(Arc::new(query_planner)))
}

#[cfg(feature = "cugraph")]
pub(crate) fn session_state_with_native_execution_config(
    state: &SessionState,
    native_execution_config: NativeExecutionConfig,
    input_name: String,
    sink: InputPlanningSink,
) -> Option<SessionState> {
    let optimizer_config =
        installed_algeon_native_optimizer_config(state)?.with_native_execution_config(native_execution_config);
    let relational_rewrite_enabled = optimizer_config.execution_mode().rewrites_relational_plans();
    let rule = Arc::new(AlgeonNativePhysicalOptimizerRule::new_cugraph_subplan(optimizer_config, input_name, sink));
    let mut rules = state.physical_optimizers().to_vec();
    // The outer optimizer run revisits this subtree through `CugraphAlgoExec`'s
    // children. DataFusion forbids `JoinSelection` from swapping a hash join
    // after `FilterPushdown(Post)` attached its dynamic filter, so only the
    // outer run may construct dynamic filters.
    rules.retain(|existing| existing.name() != DATAFUSION_POST_OPTIMIZATION_FILTER_PUSHDOWN_RULE_NAME);
    install_algeon_native_rules(&mut rules, rule);
    Some(build_cugraph_subplan_state(state, rules, relational_rewrite_enabled))
}

#[cfg(feature = "cugraph")]
fn build_cugraph_subplan_state(
    state: &SessionState,
    rules: PhysicalOptimizerRules,
    relational_rewrite_enabled: bool,
) -> SessionState {
    // Graph edge and predicate sources feed graph construction or host-side
    // staging, so each nested scan must present one ordered run. A declared
    // fixture ordering (the source-sorted DBLP layout) only survives from a
    // single file group, and native graph ingress parallelizes reads internally.
    // `new_from_existing` disables default catalog creation because the nested
    // planner shares the parent catalog list. Preserve that property after
    // changing subplan parallelism: recreating the default catalog would
    // overwrite the parent's registered relation providers.
    let subplan_config = if relational_rewrite_enabled {
        state.config().clone().with_target_partitions(1)
    } else {
        state.config().clone()
    }
    .with_create_default_catalog_and_schema(false);
    SessionStateBuilder::new_from_existing(state.clone())
        .with_config(subplan_config)
        .with_physical_optimizer_rules(rules)
        .build()
}

/// The execution config that an extension planner copies into the GPU node it
/// builds for `session`: the installed native rule's config, or the bounded
/// planning defaults without one, with the session invocation's execution
/// inputs applied.
pub(crate) fn planning_native_execution_config(session: &dyn Session) -> NativeExecutionConfig {
    let config = installed_algeon_native_optimizer_config(session)
        .map(|config| config.native_execution_config().clone())
        .unwrap_or_default();
    match Invocation::of_options(session.config_options()) {
        Some(invocation) => invocation.execution_config(config),
        None => config,
    }
}

/// Whether a vector search that is planned for `session` can use an index in a
/// GPU cache. Without a cache share there is none, and outside the native modes
/// DataFusion computes the inputs, which then have no identity to look up.
pub(crate) fn can_use_resident_indexes(session: &dyn Session) -> bool {
    installed_algeon_native_optimizer_config(session).is_some_and(|config| {
        config.execution_mode().rewrites_relational_plans()
            && config
                .native_execution_config()
                .query_admission_source()
                .is_some_and(|source| source.session().has_resident_cache())
    })
}

pub(crate) fn installed_algeon_native_optimizer_config(session: &dyn Session) -> Option<NativeOptimizerConfig> {
    installed_algeon_native_optimizer_config_from_rules(session.physical_optimizers())
}

fn installed_algeon_native_optimizer_config_from_rules(
    rules: &[Arc<dyn PhysicalOptimizerRule + Send + Sync>],
) -> Option<NativeOptimizerConfig> {
    rules.iter().find_map(|rule| algeon_native_optimizer_config_from_rule(rule.as_ref()))
}

fn algeon_native_optimizer_config_from_rule(
    rule: &(dyn PhysicalOptimizerRule + Send + Sync),
) -> Option<NativeOptimizerConfig> {
    let rule = rule as &dyn std::any::Any;
    rule.downcast_ref::<AlgeonNativePhysicalOptimizerRule>().map(|native| native.config().clone())
}

/// The function counters of the backend bound to `builder`.
fn builder_function_metrics(builder: &mut SessionStateBuilder) -> Option<GpuFunctionMetrics> {
    let installed = builder
        .physical_optimizers()
        .as_ref()
        .and_then(|optimizer| installed_algeon_native_optimizer_config_from_rules(&optimizer.rules));
    installed
        .or_else(|| {
            builder.physical_optimizer_rules().as_deref().and_then(installed_algeon_native_optimizer_config_from_rules)
        })
        .and_then(|config| config.native_execution_config().function_metrics())
}

fn install_gpu_coverage_table_function(builder: &mut SessionStateBuilder) {
    let function = gpu_coverage_table_function();
    builder.table_functions().get_or_insert_with(Default::default).insert(function.name().to_string(), function);
}

/// Every rule the builder holds, from the optimizer it was given and from the
/// rules added one by one, so the list installed back is complete.
fn take_physical_optimizer_rules(builder: &mut SessionStateBuilder) -> PhysicalOptimizerRules {
    let mut rules = builder
        .physical_optimizers()
        .take()
        .map(|optimizer| optimizer.rules)
        .unwrap_or_else(|| PhysicalOptimizer::new().rules);

    if let Some(pending_rules) = builder.physical_optimizer_rules().take() {
        rules.extend(pending_rules);
    }

    rules
}

/// Orders Algeon physical optimizer rules in the pipeline. The count-only probe
/// runs before DataFusion aggregate statistics; the final rewrite, whose last
/// step enforces the DataFusion CPU policy, runs after every rule in `rules`.
fn install_algeon_native_rules(
    rules: &mut PhysicalOptimizerRules,
    native_rule: Arc<AlgeonNativePhysicalOptimizerRule>,
) {
    rules.retain(|existing| {
        existing.name() != ALGEON_NATIVE_PHYSICAL_OPTIMIZER_RULE_NAME
            && existing.name() != ALGEON_NATIVE_COUNT_ONLY_PHYSICAL_OPTIMIZER_RULE_NAME
    });
    let count_only_rule = Arc::new(native_rule.count_only_probe_rule());
    let insertion_position =
        rules.iter().position(|existing| existing.name() == DATAFUSION_AGGREGATE_STATISTICS_RULE_NAME).unwrap_or(0);
    rules.insert(insertion_position, count_only_rule);
    rules.push(native_rule);
}

#[cfg(all(test, feature = "cugraph"))]
mod tests {
    use arrow::datatypes::{DataType, Field, Fields, Schema, SchemaRef};
    use datafusion::{
        physical_plan::{ExecutionPlan, empty::EmptyExec, union::UnionExec},
        prelude::{SessionConfig, SessionContext},
    };

    use super::*;
    use crate::{backend::InstalledTestGpuBackend, error::DataFusionErrorExt, native_exec::QueryAdmissionSource};

    /// Native lowering rejects struct columns, so this plan stays on DataFusion.
    fn cpu_only_plan(schema: SchemaRef) -> Arc<dyn ExecutionPlan> {
        UnionExec::try_new(vec![Arc::new(EmptyExec::new(Arc::clone(&schema))), Arc::new(EmptyExec::new(schema))])
            .expect("union over empty inputs")
    }

    fn struct_schema() -> SchemaRef {
        let fields = Fields::from(vec![Field::new("x", DataType::Int64, true)]);
        Arc::new(Schema::new(vec![Field::new("s", DataType::Struct(fields), true)]))
    }

    fn admission_source(backend: &InstalledTestGpuBackend) -> QueryAdmissionSource {
        backend
            .optimizer_config()
            .native_execution_config()
            .query_admission_source()
            .expect("installed backend must provide admission authority")
    }

    #[test]
    fn cugraph_installation_order_preserves_same_backend_admission_authority() {
        let backend = InstalledTestGpuBackend::new();

        let first_builder = SessionStateBuilder::new();
        let first_builder = backend.install_on(first_builder).expect("backend install");
        let first_builder = first_builder.try_with_cugraph_sql(CugraphSqlConfig::default()).expect("cugraph install");
        let first_state = first_builder.build();

        let second_builder = SessionStateBuilder::new();
        let second_builder = second_builder.try_with_cugraph_sql(CugraphSqlConfig::default()).expect("cugraph install");
        let second_builder = backend.install_on(second_builder).expect("backend install");
        let second_state = second_builder.build();

        assert!(backend.backend().is_session_state_bound(&first_state));
        assert!(backend.backend().is_session_state_bound(&second_state));

        let first_optimizer = installed_algeon_native_optimizer_config(&first_state).unwrap();
        let second_optimizer = installed_algeon_native_optimizer_config(&second_state).unwrap();
        let first_source = first_optimizer.native_execution_config().query_admission_source().unwrap();
        let second_source = second_optimizer.native_execution_config().query_admission_source().unwrap();
        let backend_source = admission_source(&backend);
        assert!(first_source.same_backend(&second_source));
        assert!(first_source.same_backend(&backend_source));
    }

    /// `FunctionsOnly` leaves relational SQL to DataFusion's own planning, so
    /// only the modes that lower relational SQL replace `ScalarSubqueryExec`
    /// with DataFusion's join rewrite.
    #[test]
    fn only_relational_native_modes_plan_uncorrelated_scalar_subqueries_as_joins() {
        let physical_scalar_subquery = |mode| {
            SessionStateBuilder::new()
                .with_algeon_native(NativeOptimizerConfig::default().with_execution_mode(mode))
                .build()
                .config()
                .options()
                .optimizer
                .enable_physical_uncorrelated_scalar_subquery
        };
        assert!(physical_scalar_subquery(GpuExecutionMode::FunctionsOnly));
        assert!(!physical_scalar_subquery(GpuExecutionMode::NativePreferred));
        assert!(!physical_scalar_subquery(GpuExecutionMode::NativeRequired));
    }

    /// Under `native_required` a session DataFusion plans for several
    /// partitions gets shapes native lowering rejects, such as a per-partition
    /// limit, so the session plans one partition whatever the caller set.
    #[test]
    fn only_native_required_sessions_replace_the_callers_target_partitions() {
        let target_partitions = |mode| {
            SessionStateBuilder::new()
                .with_config(SessionConfig::new().with_target_partitions(8))
                .with_algeon_native(NativeOptimizerConfig::default().with_execution_mode(mode))
                .build()
                .config()
                .target_partitions()
        };
        assert_eq!(target_partitions(GpuExecutionMode::NativeRequired), 1);
        assert_eq!(target_partitions(GpuExecutionMode::NativePreferred), 8);
        assert_eq!(target_partitions(GpuExecutionMode::FunctionsOnly), 8);
    }

    /// A cuGraph input subplan is a child of the query root, so its final
    /// rewrite leaves the DataFusion CPU policy to the outer run.
    #[test]
    fn cugraph_subplanning_leaves_the_cpu_policy_to_the_outer_run() {
        let optimizer_config = NativeOptimizerConfig::default().with_execution_mode(GpuExecutionMode::NativeRequired);
        let state = SessionStateBuilder::new().with_algeon_native(optimizer_config.clone()).build();
        let nested = session_state_with_native_execution_config(
            &state,
            optimizer_config.native_execution_config().clone(),
            "cugraph_test_input".to_string(),
            InputPlanningSink::default(),
        )
        .expect("nested cuGraph planning requires installed native selection");
        let final_rewrite = |state: &SessionState| {
            Arc::clone(
                state
                    .physical_optimizers()
                    .iter()
                    .find(|rule| rule.name() == ALGEON_NATIVE_PHYSICAL_OPTIMIZER_RULE_NAME)
                    .expect("installed final native rewrite"),
            )
        };
        let cpu_plan = || cpu_only_plan(struct_schema());
        let options = ConfigOptions::default();

        assert!(final_rewrite(&state).optimize(cpu_plan(), &options).is_err());
        assert!(final_rewrite(&nested).optimize(cpu_plan(), &options).is_ok());
    }

    /// A rule the builder holds when the native rules are installed runs
    /// before the final rewrite, so the rewrite's DataFusion CPU check sees
    /// that rule's output.
    #[tokio::test]
    async fn final_rewrite_checks_the_output_of_rules_installed_before_it() {
        #[derive(Debug)]
        struct ReplaceWithCpuUnion;

        impl PhysicalOptimizerRule for ReplaceWithCpuUnion {
            fn optimize(
                &self,
                plan: Arc<dyn ExecutionPlan>,
                _config: &ConfigOptions,
            ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
                Ok(cpu_only_plan(plan.schema()))
            }

            fn name(&self) -> &str {
                "replace_with_cpu_union"
            }

            fn schema_check(&self) -> bool {
                true
            }
        }

        let state = SessionStateBuilder::new_with_default_features()
            .with_physical_optimizer_rule(Arc::new(ReplaceWithCpuUnion))
            .with_algeon_native(NativeOptimizerConfig::default().with_execution_mode(GpuExecutionMode::NativeRequired))
            .build();
        let rule_names = state.physical_optimizers().iter().map(|rule| rule.name()).collect::<Vec<_>>();
        assert_eq!(
            rule_names[rule_names.len() - 2..],
            ["replace_with_cpu_union", ALGEON_NATIVE_PHYSICAL_OPTIMIZER_RULE_NAME]
        );

        let failure = SessionContext::new_with_state(state)
            .sql("SELECT named_struct('x', 1) AS s")
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .expect_err("the final rewrite rejects the CPU plan the earlier rule produced");
        let error = failure.find_algeon_error().expect("typed adapter error");
        assert_eq!(error.code(), ErrorCode::FinalPlanRequirementUnsatisfied);
        assert_eq!(error.fact_value("physical_plan_root"), Some("UnionExec"));
    }

    #[test]
    fn cugraph_subplanning_leaves_dynamic_filter_pushdown_to_the_outer_run() {
        let optimizer_config = NativeOptimizerConfig::default().with_execution_mode(GpuExecutionMode::NativeRequired);
        let state =
            SessionStateBuilder::new_with_default_features().with_algeon_native(optimizer_config.clone()).build();
        let nested = session_state_with_native_execution_config(
            &state,
            optimizer_config.native_execution_config().clone(),
            "cugraph_test_input".to_string(),
            InputPlanningSink::default(),
        )
        .expect("nested cuGraph planning requires installed native selection");
        let is_post_pushdown = |rule: &Arc<dyn PhysicalOptimizerRule + Send + Sync>| {
            rule.name() == DATAFUSION_POST_OPTIMIZATION_FILTER_PUSHDOWN_RULE_NAME
        };

        assert!(state.physical_optimizers().iter().any(is_post_pushdown));
        assert!(!nested.physical_optimizers().iter().any(is_post_pushdown));
    }

    #[test]
    fn cugraph_subplanning_plans_single_group_scans_for_declared_orderings() {
        let optimizer_config = NativeOptimizerConfig::default().with_execution_mode(GpuExecutionMode::NativePreferred);
        let state = SessionStateBuilder::new()
            .with_config(SessionConfig::new().with_target_partitions(4))
            .with_algeon_native(optimizer_config.clone())
            .build();
        let nested = session_state_with_native_execution_config(
            &state,
            optimizer_config.native_execution_config().clone(),
            "cugraph_test_input".to_string(),
            InputPlanningSink::default(),
        )
        .expect("nested cuGraph planning requires installed native selection");
        assert_eq!(nested.config().target_partitions(), 1);
        // Under `native_preferred` the caller's own session keeps its parallelism.
        assert_eq!(state.config().target_partitions(), 4);
    }

    #[test]
    fn functions_only_cugraph_subplanning_preserves_parent_parallelism() {
        let optimizer_config = NativeOptimizerConfig::default().with_execution_mode(GpuExecutionMode::FunctionsOnly);
        let state = SessionStateBuilder::new()
            .with_config(SessionConfig::new().with_target_partitions(4))
            .with_algeon_native(optimizer_config.clone())
            .build();
        let nested = session_state_with_native_execution_config(
            &state,
            optimizer_config.native_execution_config().clone(),
            "cugraph_test_input".to_string(),
            InputPlanningSink::default(),
        )
        .expect("nested cuGraph planning requires installed native selection");

        assert_eq!(nested.config().target_partitions(), 4);
    }
}
