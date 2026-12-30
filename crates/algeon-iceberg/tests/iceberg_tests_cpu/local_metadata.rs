//! A catalog with a local metadata mirror, against in-process REST and S3
//! services that record every request.

use algeon::{error::ErrorCode, server::ServerIcebergLocalMetadataMiss};
use datafusion::prelude::SessionContext;
use iceberg::table::Table;

use crate::{
    remote::RemoteLake,
    support::{plan_failure, sorted_ids},
};

const IDS: &str = "SELECT id FROM iceberg.ns.people";

/// The location of the manifest the table's current snapshot added.
async fn added_manifest(table: &Table) -> String {
    let snapshot = table.metadata().current_snapshot().unwrap();
    let manifests = table.manifest_list_reader(snapshot).load().await.unwrap();
    let added = manifests
        .entries()
        .iter()
        .filter(|manifest| manifest.added_snapshot_id == snapshot.snapshot_id())
        .collect::<Vec<_>>();
    let [manifest] = added.as_slice() else { panic!("one append adds one manifest: {added:?}") };
    manifest.manifest_path.clone()
}

#[tokio::test]
async fn a_complete_mirror_answers_a_first_query_with_remote_parquet_and_no_metadata_request() {
    let lake = RemoteLake::start().await;
    lake.people().await;
    let ctx = SessionContext::new();
    lake.register(&ctx, None).await;
    let baseline = sorted_ids(&ctx, IDS).await;
    assert_eq!(baseline, [1, 2, 101, 102]);
    let requests = lake.take_requests();
    assert!(!requests.metadata.is_empty(), "without a mirror, metadata comes from S3: {requests:?}");

    lake.synchronize(&[]);
    for on_miss in [ServerIcebergLocalMetadataMiss::Remote, ServerIcebergLocalMetadataMiss::Error] {
        let ctx = SessionContext::new();
        lake.register(&ctx, Some(on_miss)).await;
        assert_eq!(sorted_ids(&ctx, IDS).await, baseline, "{on_miss:?}");
        let requests = lake.take_requests();
        assert!(requests.metadata.is_empty(), "{on_miss:?}: {requests:?}");
        assert!(requests.parquet_gets() > 0, "{on_miss:?}: {requests:?}");
        assert!(requests.table_loads("people") > 0, "{on_miss:?}: {requests:?}");
    }
}

/// The mirror holds the new snapshot's manifest list but not the manifest it
/// added, in a session that has already read the previous snapshot.
#[tokio::test]
async fn a_new_commit_with_one_unsynchronized_manifest_follows_on_miss_and_never_returns_old_rows() {
    for on_miss in [ServerIcebergLocalMetadataMiss::Remote, ServerIcebergLocalMetadataMiss::Error] {
        let lake = RemoteLake::start().await;
        let table = lake.people().await;
        lake.synchronize(&[]);
        let ctx = SessionContext::new();
        lake.register(&ctx, Some(on_miss)).await;
        assert_eq!(sorted_ids(&ctx, IDS).await, [1, 2, 101, 102]);

        let table = lake.append_people(&table, &[201]).await;
        let manifest = added_manifest(&table).await;
        lake.synchronize(&[&manifest]);
        lake.take_requests();
        match on_miss {
            ServerIcebergLocalMetadataMiss::Remote => {
                assert_eq!(sorted_ids(&ctx, IDS).await, [1, 2, 101, 102, 201]);
                let requests = lake.take_requests();
                assert!(!requests.metadata.is_empty(), "{requests:?}");
                assert!(
                    requests.metadata.iter().all(|request| request.location() == manifest),
                    "{manifest}: {requests:?}"
                );
                assert!(!lake.is_mirrored(&manifest), "a remote read must not fill the mirror");
            },
            ServerIcebergLocalMetadataMiss::Error => {
                let failure = plan_failure(&ctx, IDS).await;
                assert_eq!(failure.code, ErrorCode::SourceObjectNotFound);
                assert_eq!(failure.fact("local_metadata_failure"), Some("missing"));
                assert_eq!(failure.fact("metadata_location"), Some(manifest.as_str()));
                let requests = lake.take_requests();
                assert!(requests.metadata.is_empty(), "{requests:?}");

                lake.synchronize(&[]);
                assert_eq!(sorted_ids(&ctx, IDS).await, [1, 2, 101, 102, 201]);
                let requests = lake.take_requests();
                assert!(requests.metadata.is_empty(), "{requests:?}");
            },
        }
    }
}
