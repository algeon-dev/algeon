//! Whether the files of a planned scan still are the files that were planned.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::Arc,
};

use datafusion::{
    common::{Result as DataFusionResult, internal_err},
    datasource::{
        listing::PartitionedFile,
        physical_plan::{FileScanConfig, ParquetSource},
        source::DataSourceExec,
    },
    execution::{object_store::ObjectStoreUrl, runtime_env::RuntimeEnv},
    object_store::{
        Error as ObjectStoreError, ObjectStore, ObjectStoreExt, local::LocalFileSystem, path::Path as ObjectStorePath,
    },
    physical_plan::ExecutionPlan,
};
use futures::{StreamExt, TryStreamExt, stream::iter};
use query_planning::{
    plan::{PlanNode, QueryPlan},
    source::{ParquetSourceLocation, SourceNode},
};

use crate::{
    native::footers::{local_content_identity, planned_local_identity},
    native_exec::ImmutableFile,
};

/// Object metadata requests of one check that run at the same time.
const CONCURRENT_REQUESTS: usize = 64;

/// Whether every file that `plan` reads has the identity that planning recorded.
///
/// A caller that combines the rows of a finished read with other data of the
/// planned files asks this after the read. An unchanged identity then proves
/// that the read saw the planned content. A table format can state that its
/// files never change, and then they are not checked. An object whose store
/// gave it no identity cannot be checked. A store that does not answer is an
/// error, and an object that is gone has changed.
pub(crate) async fn source_files_are_unchanged(plan: &QueryPlan, runtime_env: &RuntimeEnv) -> DataFusionResult<bool> {
    let files = plan
        .nodes()
        .iter()
        .filter_map(|node| match &node.kind {
            PlanNode::Source(source) => match source.as_ref() {
                SourceNode::LocalParquet(source) => Some(source),
                _ => None,
            },
            _ => None,
        })
        .flat_map(|source| {
            source
                .files
                .iter()
                .filter(|file| !file.is_immutable && !file.row_groups.as_ref().is_some_and(Vec::is_empty))
        });
    let mut objects = Vec::new();
    for file in files {
        match &file.location {
            ParquetSourceLocation::LocalPath(path) => {
                if !local_file_is_unchanged(path, &file.stable_id) {
                    return Ok(false);
                }
            },
            ParquetSourceLocation::ObjectStoreUri { uri, .. } => {
                if let Some(identity) = &file.resolved_source.content_identity {
                    objects.push(PlannedObject::new(uri, identity.clone(), runtime_env)?);
                }
            },
        }
    }
    objects_are_unchanged(objects).await
}

/// The planned local identities of Parquet files under DataFusion scans.
/// Object store scans already carry their planned object metadata.
#[derive(Clone, Debug, Default)]
pub(crate) struct PlannedHostParquetFiles(Arc<BTreeMap<PathBuf, Option<String>>>);

impl PlannedHostParquetFiles {
    pub(crate) fn capture(inputs: &[Arc<dyn ExecutionPlan>]) -> Self {
        let filesystem = LocalFileSystem::new();
        let mut identities = BTreeMap::new();
        let mut pending = inputs.iter().collect::<Vec<_>>();
        while let Some(plan) = pending.pop() {
            pending.extend(plan.children());
            let Some(scan) = plan.downcast_ref::<DataSourceExec>() else { continue };
            let Some((config, _)) = scan.downcast_to_file_source::<ParquetSource>() else { continue };
            if config.object_store_url == ObjectStoreUrl::local_filesystem() {
                for file in mutable_files(config) {
                    if let Ok(path) = filesystem.path_to_filesystem(&file.object_meta.location) {
                        identities.entry(path).or_insert_with_key(|path| planned_local_identity(path).ok());
                    }
                }
            }
        }
        Self(Arc::new(identities))
    }

    /// Physical rewrites may replace a scan or repartition its files while
    /// keeping the metadata it already used for planning.
    pub(crate) fn preserve(&mut self, previous: &Self) {
        for (path, identity) in Arc::make_mut(&mut self.0) {
            if let Some(previous) = previous.0.get(path) {
                identity.clone_from(previous);
            }
        }
    }

    pub(crate) async fn scan_is_unchanged(
        &self,
        scan: &DataSourceExec,
        runtime_env: &RuntimeEnv,
    ) -> DataFusionResult<bool> {
        let Some((config, _)) = scan.downcast_to_file_source::<ParquetSource>() else { return Ok(true) };
        let filesystem = (config.object_store_url == ObjectStoreUrl::local_filesystem()).then(LocalFileSystem::new);
        let mut checked = BTreeSet::new();
        let mut objects = Vec::new();
        for file in mutable_files(config) {
            let object = &file.object_meta;
            let identity = object.e_tag.as_ref().or(object.version.as_ref());
            if !checked.insert((&object.location, identity)) {
                continue;
            }
            if let Some(filesystem) = &filesystem
                && let Ok(path) = filesystem.path_to_filesystem(&object.location)
                && let Some(Some(expected)) = self.0.get(&path)
            {
                if !local_file_is_unchanged(&path, expected) {
                    return Ok(false);
                }
                continue;
            }
            if let Some(identity) = identity {
                objects.push(PlannedObject {
                    store: runtime_env.object_store(&config.object_store_url)?,
                    path: object.location.clone(),
                    identity: identity.clone(),
                });
            }
        }
        objects_are_unchanged(objects).await
    }
}

fn mutable_files(config: &FileScanConfig) -> impl Iterator<Item = &PartitionedFile> {
    config
        .file_groups
        .iter()
        .flat_map(|group| group.files())
        .filter(|file| file.extensions.get::<ImmutableFile>().is_none())
}

fn local_file_is_unchanged(path: &Path, expected: &str) -> bool {
    local_content_identity(path).is_ok_and(|identity| identity == expected)
}

async fn objects_are_unchanged(objects: Vec<PlannedObject>) -> DataFusionResult<bool> {
    iter(objects)
        .map(PlannedObject::check_identity)
        .buffer_unordered(CONCURRENT_REQUESTS)
        .try_all(|unchanged| async move { unchanged })
        .await
}

struct PlannedObject {
    store: Arc<dyn ObjectStore>,
    path: ObjectStorePath,
    identity: String,
}

impl PlannedObject {
    fn new(uri: &str, identity: String, runtime_env: &RuntimeEnv) -> DataFusionResult<Self> {
        let location = uri.split_once("://").and_then(|(scheme, location)| Some((scheme, location.split_once('/')?)));
        let Some((scheme, (bucket, key))) = location else {
            return internal_err!("a planned object has no bucket or key");
        };
        let store = ObjectStoreUrl::parse(format!("{scheme}://{bucket}/"))?;
        Ok(Self {
            store: runtime_env.object_store(&store)?,
            path: ObjectStorePath::parse(key).map_err(ObjectStoreError::from)?,
            identity,
        })
    }

    async fn check_identity(self) -> DataFusionResult<bool> {
        match self.store.head(&self.path).await {
            // Planning takes the ETag, or the version of an object without one.
            Ok(object) => Ok(object.e_tag.or(object.version).is_some_and(|identity| identity == self.identity)),
            Err(ObjectStoreError::NotFound { .. }) => Ok(false),
            Err(error) => Err(error.into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion::{
        datasource::{physical_plan::FileScanConfigBuilder, table_schema::TableSchema},
        object_store::{PutPayload, memory::InMemory},
    };
    use query_planning::{
        plan::QueryPlanBuilder,
        source::{CredentialMode, LocalParquetFile, LocalParquetSource, ResolvedParquetSource},
    };
    use url::Url;

    use super::*;

    fn scan(file: LocalParquetFile) -> QueryPlan {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let source = LocalParquetSource::from_files(vec![file], schema, vec!["id".into()]);
        let mut builder = QueryPlanBuilder::new();
        let root = builder.add_source(SourceNode::LocalParquet(source));
        builder.finish_gpu_resident(root).expect("scan plan")
    }

    #[tokio::test]
    async fn an_overwritten_object_is_changed_unless_its_format_forbids_it() {
        let store = Arc::new(InMemory::new());
        let path = ObjectStorePath::from("table/part one.parquet");
        store.put(&path, PutPayload::from_static(b"first")).await.expect("put");
        let object = store.head(&path).await.expect("head");
        let identity = object.e_tag.clone().expect("ETag");
        let table = TableSchema::builder(Arc::new(Schema::empty())).build();
        let host_scan = DataSourceExec::from_data_source(
            FileScanConfigBuilder::new(
                ObjectStoreUrl::parse("s3://bucket").expect("URL"),
                Arc::new(ParquetSource::new(table)),
            )
            .with_file(object.into())
            .build(),
        );
        let host_files = PlannedHostParquetFiles::default();
        let runtime_env = RuntimeEnv::default();
        runtime_env.register_object_store(&Url::parse("s3://bucket").expect("URL"), Arc::clone(&store) as _);
        let uri = "s3://bucket/table/part one.parquet";
        let resolved = ResolvedParquetSource::remote_kvikio(uri, CredentialMode::None).with_content_identity(identity);
        let file = LocalParquetFile::from_resolved_parquet_source(resolved).expect("remote file");
        let immutable = scan(file.clone().with_immutable_content());
        let plan = scan(file.clone());
        assert!(source_files_are_unchanged(&plan, &runtime_env).await.expect("check"));

        assert!(host_files.scan_is_unchanged(&host_scan, &runtime_env).await.expect("check host scan"));
        store.put(&path, PutPayload::from_static(b"other")).await.expect("overwrite");
        assert!(!host_files.scan_is_unchanged(&host_scan, &runtime_env).await.expect("check host scan"));
        assert!(!source_files_are_unchanged(&plan, &runtime_env).await.expect("check"));
        assert!(source_files_are_unchanged(&immutable, &runtime_env).await.expect("check"));
        // A pruned file is not read.
        assert!(source_files_are_unchanged(&scan(file.with_row_groups(vec![])), &runtime_env).await.expect("check"));
        store.delete(&path).await.expect("delete");
        assert!(!source_files_are_unchanged(&plan, &runtime_env).await.expect("check"));
    }
}
