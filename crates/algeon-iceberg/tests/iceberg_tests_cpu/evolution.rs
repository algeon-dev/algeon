use crate::{
    evolution_fixture::{TOTALS, VALUES, cases, check_totals, check_values, prepare},
    support::{Warehouse, file_scan, plan, sorted_ids},
};

#[tokio::test]
async fn evolved_snapshots_apply_casts_initial_defaults_and_per_file_identity_values() {
    let warehouse = Warehouse::new().await;
    prepare(&warehouse).await;
    let ctx = warehouse.session().await;
    for (sql, expected) in cases() {
        assert_eq!(sorted_ids(&ctx, sql).await, expected, "{sql}");
    }
    check_values(&ctx.sql(VALUES).await.unwrap().collect().await.unwrap());
    check_totals(&ctx.sql(TOTALS).await.unwrap().collect().await.unwrap());
    for (predicate, file) in [
        ("number > 2147483647", "evolved-new.parquet"),
        ("weight > 1.125", "evolved-old.parquet"),
        ("amount < CAST('-9999.99' AS DECIMAL(10, 2))", "evolved-new.parquet"),
        ("bonus = 7", "evolved-old.parquet"),
        ("region > 11", "evolved-new.parquet"),
    ] {
        let sql = format!("SELECT id FROM iceberg.ns.evolved WHERE {predicate}");
        let scan = file_scan(&plan(&ctx, &sql).await.unwrap());
        let files = scan.file_groups.iter().flat_map(|group| group.iter()).collect::<Vec<_>>();
        assert_eq!(files.len(), 1, "{sql}");
        assert!(files[0].object_meta.location.as_ref().ends_with(file), "{sql}");
    }
}
