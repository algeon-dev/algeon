//! Whether the files of a planned scan still are the files that were planned.

use std::sync::Arc;

use datafusion::{
    common::{Result as DataFusionResult, internal_err},
    execution::{object_store::ObjectStoreUrl, runtime_env::RuntimeEnv},
    object_store::{Error as ObjectStoreError, ObjectStore, ObjectStoreExt, path::Path as ObjectStorePath},
};
use futures::{StreamExt, TryStreamExt, stream::iter};
use query_planning::{
    plan::{PlanNode, QueryPlan},
    source::{ParquetSourceLocation, SourceNode, local_content_identity},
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
                if !local_content_identity(path).is_ok_and(|identity| identity == file.stable_id) {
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
    use datafusion::object_store::{PutPayload, memory::InMemory};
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
        let identity = store.head(&path).await.expect("head").e_tag.expect("ETag");
        let runtime_env = RuntimeEnv::default();
        runtime_env.register_object_store(&Url::parse("s3://bucket").expect("URL"), Arc::clone(&store) as _);
        let uri = "s3://bucket/table/part one.parquet";
        let resolved = ResolvedParquetSource::remote_kvikio(uri, CredentialMode::None).with_content_identity(identity);
        let file = LocalParquetFile::from_resolved_parquet_source(resolved).expect("remote file");
        let immutable = scan(file.clone().with_immutable_content());
        let plan = scan(file.clone());
        assert!(source_files_are_unchanged(&plan, &runtime_env).await.expect("check"));

        store.put(&path, PutPayload::from_static(b"other")).await.expect("overwrite");
        assert!(!source_files_are_unchanged(&plan, &runtime_env).await.expect("check"));
        assert!(source_files_are_unchanged(&immutable, &runtime_env).await.expect("check"));
        // A pruned file is not read.
        assert!(source_files_are_unchanged(&scan(file.with_row_groups(vec![])), &runtime_env).await.expect("check"));
        store.delete(&path).await.expect("delete");
        assert!(!source_files_are_unchanged(&plan, &runtime_env).await.expect("check"));
    }
}
