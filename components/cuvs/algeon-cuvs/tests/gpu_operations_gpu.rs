use std::{
    collections::BTreeSet,
    ops::Deref,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use arrow::{
    array::{FixedSizeListArray, Float32Array, Int8Array, ListArray, UInt8Array},
    buffer::{OffsetBuffer, ScalarBuffer},
    datatypes::{DataType as ArrowDataType, Field, Schema},
    record_batch::RecordBatch,
};
use cudf::{
    CacheAllocationDomain, DataFrame, DeviceMemoryResource, ErrorCode, Runtime, TypeId,
    core::Table,
    frame::dataframe::GpuRecordBatch,
    interop::contract::{
        ActiveLeaseBackend, CompletionAuthority, CompletionWitness, CompletionWitnessBackend, LeaseBackend,
        ProducerReadiness, Result as InteropResult,
    },
    runtime::stream::CudaStream,
    testing::{
        interop::{column_export_with_lease_backend_for_test, table_export_with_lease_backend_for_test},
        run_named_cases,
    },
};
use cuvs::{
    BruteForceIndex, CagraBuildAlgo, CagraElement, CagraIndex, CagraIndexParams, CagraSearchAlgo, CagraSearchParams,
    CuvsResources, DeviceBuffer, DistanceMetric, ErrorKind, IndexShape, IvfElement, IvfFlatIndex, IvfFlatIndexParams,
    IvfFlatSearchParams, IvfPqIndex, IvfPqIndexParams, IvfPqSearchParams, KMeansInit, KMeansMetric, KMeansModel,
    KMeansParams, MatrixLayout, OwnedMatrix, PcaOutputBuffers, PcaParams, RowFilter, StreamPoolCoverage,
    ValidatedDeviceTensor, fit_transform_owned, pairwise_distance_into, select_k_into,
};

#[derive(Debug)]
struct TrackingWitness {
    synchronizations: Arc<AtomicUsize>,
}

unsafe impl CompletionWitnessBackend for TrackingWitness {
    fn is_ready(&self) -> InteropResult<bool> {
        Ok(false)
    }

    fn synchronize(&self) -> InteropResult<()> {
        self.synchronizations.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

#[derive(Debug)]
struct TrackingLeaseBackend {
    synchronizations: Arc<AtomicUsize>,
}

unsafe impl ActiveLeaseBackend for TrackingLeaseBackend {
    fn complete(
        &self,
        _readiness: ProducerReadiness<'_>,
        _completion: CompletionAuthority<'_>,
    ) -> InteropResult<Option<CompletionWitness>> {
        Ok(Some(CompletionWitness::new(Arc::new(TrackingWitness {
            synchronizations: Arc::clone(&self.synchronizations),
        }))))
    }

    fn drop_incomplete(
        &self,
        _readiness: ProducerReadiness<'_>,
        _completion: CompletionAuthority<'_>,
    ) -> InteropResult<()> {
        self.synchronizations.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

const TEST_RESERVATION_LIMIT_BYTES: usize = 1 << 30;
// Its float32 squared norm rounds to exactly 1.0, the norm of `[1.0, 0.0]`, while the true squared
// L2 distance between the two is about 3.99987e-4 (AR-009).
const NEAR_UNIT_ROW: [f32; 2] = [0.999_800_006_666_577_8_f64 as f32, 0.019_998_666_693_333_08_f64 as f32];
const NEAR_UNIT_SQUARED_L2: f32 = 3.999_87e-4;
static NEXT_RESERVATION_ID: AtomicUsize = AtomicUsize::new(0xC0_0000);

fn near_unit_64_dataset() -> ([f32; 64], Vec<[f32; 64]>) {
    let query = [0.125_f32; 64];
    let mut first = query;
    first[..2].copy_from_slice(&[0.123_882_561_922_073_36_f64 as f32, 0.126_107_528_805_732_73_f64 as f32]);
    let mut second = query;
    second[..2].copy_from_slice(&[0.122_283_816_337_585_45_f64 as f32, 0.127_658_396_959_304_8_f64 as f32]);
    let mut far = query;
    far[0] = 1.0;
    let rows = (0..80)
        .map(|row| match row {
            0..10 if row % 2 == 0 => first,
            0..10 => second,
            10..20 => query,
            _ => far,
        })
        .collect();
    (query, rows)
}

fn squared_l2_oracle(query: &[f32], row: &[f32]) -> f64 {
    query.iter().zip(row).map(|(&query, &value)| (f64::from(query) - f64::from(value)).powi(2)).sum()
}

struct CoveredCuvsResources {
    _coverage: StreamPoolCoverage,
    resources: CuvsResources,
}

impl Deref for CoveredCuvsResources {
    type Target = CuvsResources;

    fn deref(&self) -> &Self::Target {
        &self.resources
    }
}

fn resources() -> (Arc<Runtime>, CoveredCuvsResources, cudf::StreamReservationLease) {
    resources_with_limit(TEST_RESERVATION_LIMIT_BYTES)
}

fn resources_with_limit(limit_bytes: usize) -> (Arc<Runtime>, CoveredCuvsResources, cudf::StreamReservationLease) {
    assert!(cudf::DeviceId::count().expect("query CUDA device count") > 0);
    let runtime = Arc::new(Runtime::new().expect("runtime"));
    let reservation_id = NEXT_RESERVATION_ID.fetch_add(1, Ordering::Relaxed) as u64;
    let manager = runtime.device_memory_manager().expect("device manager");
    let domain = manager
        .query_memory_domain(reservation_id, cudf::QueryMemoryDomainOptions::new(limit_bytes))
        .expect("test query domain");
    let reservation =
        domain.reserve_stream(runtime.stream(), reservation_id, limit_bytes).expect("test stream reservation");
    let resources = CuvsResources::for_runtime(Arc::clone(&runtime)).expect("cuVS resources");
    let coverage = resources.stream_pool_coverage(Some(&reservation)).expect("cover RAFT pool streams");
    (runtime, CoveredCuvsResources { _coverage: coverage, resources }, reservation)
}

fn i64_to_host(runtime: &Runtime, buffer: DeviceBuffer<i64>) -> Vec<i64> {
    let len = buffer.len();
    runtime
        .column_from_device_buffer(buffer.into_inner(), len, TypeId::Int64)
        .expect("adopt i64 output")
        .to_vec::<i64>()
        .expect("copy i64 output")
}

fn i32_to_host(runtime: &Runtime, buffer: DeviceBuffer<i32>) -> Vec<i32> {
    let len = buffer.len();
    runtime
        .column_from_device_buffer(buffer.into_inner(), len, TypeId::Int32)
        .expect("adopt i32 output")
        .to_vec::<i32>()
        .expect("copy i32 output")
}

fn f32_to_host(runtime: &Runtime, buffer: DeviceBuffer<f32>) -> Vec<f32> {
    let len = buffer.len();
    runtime
        .column_from_device_buffer(buffer.into_inner(), len, TypeId::Float32)
        .expect("adopt f32 output")
        .to_vec::<f32>()
        .expect("copy f32 output")
}

fn resources_bind_the_runtime_stream_and_current_manager() {
    let (runtime, resources, _reservation) = resources();
    assert_eq!(resources.binding_id(), runtime.binding_id());
}

fn resources_route_native_allocations_to_a_custom_runtime_memory_resource() {
    let manager_runtime = Runtime::new().expect("device-manager runtime");
    let tracked = DeviceMemoryResource::cuda_on(manager_runtime.device())
        .and_then(|resource| resource.budget_tracking_limit(TEST_RESERVATION_LIMIT_BYTES))
        .expect("tracked custom resource");
    let runtime = Arc::new(
        Runtime::builder()
            .with_device(manager_runtime.device())
            .with_memory_resource(tracked.clone())
            .build()
            .expect("custom-resource runtime"),
    );
    let resources = CuvsResources::for_runtime(runtime).expect("cuVS resources");
    let _coverage = resources.stream_pool_coverage(None).expect("route the RAFT pool stream");
    let points = (0..64_u16).map(f32::from).collect::<Vec<_>>();
    let data = DeviceBuffer::from_slice(&resources, &points).expect("dataset");
    let matrix = data.as_validated_matrix(&resources, 16, 4).expect("matrix");
    let before = tracked.budget_tracking_usage().expect("usage before build").current_bytes;

    let index =
        IvfFlatIndex::build(&resources, &matrix, IvfFlatIndexParams::new(DistanceMetric::L2Expanded, 2)).unwrap();
    assert!(tracked.budget_tracking_usage().unwrap().current_bytes > before, "the index must use the runtime resource");
    index.close().unwrap();
    assert_eq!(tracked.budget_tracking_usage().unwrap().current_bytes, before);
}

fn prepared_tensor_completion_and_incomplete_drop_are_safe() {
    let (runtime, resources, _reservation) = resources();
    let column = runtime.column_from_slice(&[1.0_f32, 2.0, 3.0, 4.0]).expect("column");
    let export = column.try_prepare_device_column_export().expect("prepared export");

    let lease =
        unsafe { resources.activate_prepared_tensor::<f32>(&export, &[2, 2], None) }.expect("activate prepared tensor");
    assert_eq!(lease.tensor().shape(), &[2, 2]);
    let completion = lease.complete().expect("complete prepared tensor");
    assert!(completion.is_ready().expect("completed read readiness"));

    let abandoned =
        unsafe { resources.activate_prepared_tensor::<f32>(&export, &[4], None) }.expect("activate abandoned tensor");
    drop(abandoned);
    assert!(runtime.stream().is_ready().expect("query stream readiness"));
}

fn prepared_completion_retains_owner_until_drop_and_synchronizes_before_release() {
    let (runtime, resources, _reservation) = resources();
    let series =
        cudf::Series::from_column(runtime.column_from_slice(&[1.0_f32, 2.0]).expect("column")).expect("series");
    let marker = Arc::new(());
    let synchronizations = Arc::new(AtomicUsize::new(0));
    let export = column_export_with_lease_backend_for_test(
        &unsafe {
            series
                .try_prepare_device_column_export()
                .expect("prepared export")
                .with_retained_owner(Arc::<()>::clone(&marker))
        },
        LeaseBackend::new(TrackingLeaseBackend { synchronizations: Arc::clone(&synchronizations) }),
    )
    .expect("lease backend");

    let completion = unsafe { resources.activate_prepared_tensor::<f32>(&export, &[2], None) }
        .expect("activate")
        .complete()
        .expect("complete");
    assert_eq!(synchronizations.load(Ordering::SeqCst), 0);
    drop(export);
    drop(series);
    assert_eq!(Arc::strong_count(&marker), 2, "completion must retain the producer owner");

    drop(completion);
    assert_eq!(synchronizations.load(Ordering::SeqCst), 1);
    assert_eq!(Arc::strong_count(&marker), 1, "owner must release only after synchronization");
}

fn prepared_completion_without_retained_owner_synchronizes_before_return() {
    let (runtime, resources, _reservation) = resources();
    let column = runtime.column_from_slice(&[1.0_f32, 2.0]).expect("column");
    let synchronizations = Arc::new(AtomicUsize::new(0));
    let export = column_export_with_lease_backend_for_test(
        &column.try_prepare_device_column_export().expect("prepared export"),
        LeaseBackend::new(TrackingLeaseBackend { synchronizations: Arc::clone(&synchronizations) }),
    )
    .expect("lease backend");

    let completion = unsafe { resources.activate_prepared_tensor::<f32>(&export, &[2], None) }
        .expect("activate")
        .complete()
        .expect("complete");
    assert!(completion.is_ready().expect("completed read readiness"));
    assert_eq!(synchronizations.load(Ordering::SeqCst), 1);
}

fn finite_fixed_size_list_witness_activates_validated_tensor() {
    let (runtime, resources, _reservation) = resources();
    let item = Arc::new(Field::new("item", ArrowDataType::Float32, false));
    let values = Arc::new(Float32Array::from(vec![0.0_f32, 0.0, 1.0, 1.0, 2.0, 2.0]));
    let lists = FixedSizeListArray::new(Arc::clone(&item), 2, values, None);
    let schema = Arc::new(Schema::new(vec![Field::new("features", ArrowDataType::FixedSizeList(item, 2), false)]));
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(lists)]).expect("record batch");
    let frame = cudf::DataFrame::from_record_batch(&runtime, &batch).expect("device dataframe");
    let gpu_batch = GpuRecordBatch::new(frame, schema).expect("GPU record batch");
    let validated = gpu_batch.try_prepare_fixed_size_list_export(0).expect("finite vector export");

    assert_eq!(validated.rows(), 3);
    assert_eq!(validated.dimension(), 2);
    assert_eq!(validated.binding_id(), resources.binding_id());
    let mismatch = resources
        .activate_validated_fixed_size_list_tensor::<i8>(&validated)
        .expect_err("requested element must match the list child");
    assert_eq!(mismatch.kind(), ErrorKind::InvalidInput);
    assert_eq!(mismatch.context_value("validated_element"), Some("Float32"));
    let lease = resources.activate_validated_fixed_size_list_tensor::<f32>(&validated).expect("validated tensor lease");
    assert_eq!(lease.tensor().shape(), &[3, 2]);
    assert_eq!(lease.tensor().binding_id(), resources.binding_id());
    let index = BruteForceIndex::build(&resources, lease.tensor(), DistanceMetric::L2Expanded).expect("build index");
    index.close().expect("close index");
    lease.complete().expect("complete vector read").synchronize().expect("synchronize vector read");
}

fn fixed_size_list_witness_rejects_non_finite_child_values() {
    let (runtime, _resources, _reservation) = resources();
    let item = Arc::new(Field::new("item", ArrowDataType::Float32, false));
    let values = Arc::new(Float32Array::from(vec![0.0_f32, 1.0, f32::NAN, 3.0]));
    let lists = FixedSizeListArray::new(Arc::clone(&item), 2, values, None);
    let schema = Arc::new(Schema::new(vec![Field::new("features", ArrowDataType::FixedSizeList(item, 2), false)]));
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(lists)]).expect("record batch");
    let frame = cudf::DataFrame::from_record_batch(&runtime, &batch).expect("device dataframe");
    let gpu_batch = GpuRecordBatch::new(frame, schema).expect("GPU record batch");

    let error = gpu_batch
        .try_prepare_fixed_size_list_export(0)
        .expect_err("non-finite FixedSizeList child values must not produce a cuVS witness");
    assert_eq!(error.code(), ErrorCode::ValueOutOfRange);
    assert!(error.message().contains("not finite"));
}

fn algorithms_reject_same_device_tensors_from_a_different_stream_binding() {
    let (producer_runtime, producer_resources, _producer_reservation) = resources();
    let values = DeviceBuffer::from_slice(&producer_resources, &[0.0_f32, 0.0, 1.0, 1.0]).expect("values");
    let tensor = values.as_validated_matrix(&producer_resources, 2, 2).expect("tensor");

    let consumer_stream = CudaStream::new().expect("consumer stream");
    let consumer_runtime = Arc::new(
        Runtime::builder()
            .with_device(producer_runtime.device())
            .with_stream(consumer_stream)
            .build()
            .expect("consumer runtime"),
    );
    let consumer_resources = CuvsResources::for_runtime(consumer_runtime).expect("consumer resources");

    let error = BruteForceIndex::build(&consumer_resources, &tensor, DistanceMetric::L2Expanded)
        .expect_err("same-device cross-stream tensors must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert!(error.message().contains("same exact runtime binding"));
    assert!(error.context_value("tensor_binding_id").is_some());
    assert!(error.context_value("resource_binding_id").is_some());
}

fn validated_packed_tensor_rejects_a_different_memory_resource_binding() {
    let (runtime, resources, _reservation) = resources();
    let custom_resource = DeviceMemoryResource::cuda_on(runtime.device()).expect("custom CUDA resource");
    let foreign_runtime = Runtime::builder()
        .with_device(runtime.device())
        .with_stream(runtime.stream().clone())
        .with_memory_resource(custom_resource)
        .build()
        .expect("foreign runtime");
    let first = foreign_runtime.column_from_slice(&[1.0_f32, 2.0]).expect("first");
    let second = foreign_runtime.column_from_slice(&[3.0_f32, 4.0]).expect("second");
    let packed =
        foreign_runtime.pack_columns(&[&first, &second], cudf::DenseMatrixLayout::RowMajor).expect("packed matrix");
    let validated = packed.validate().expect("finite matrix");

    let type_mismatch = ValidatedDeviceTensor::<f64>::from_packed(&resources, &validated)
        .expect_err("requested element must match the packed element");
    assert_eq!(type_mismatch.kind(), ErrorKind::InvalidInput);
    assert_eq!(type_mismatch.context_value("packed_element"), Some("Float32"));
    let error = ValidatedDeviceTensor::<f32>::from_packed(&resources, &validated)
        .expect_err("custom-memory-resource packed input must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert!(error.message().contains("same exact runtime binding"));
}

fn prepared_table_ingress_uses_one_root_lease_and_runtime_packing() {
    let (runtime, resources, _reservation) = resources();
    let table = Table::from_columns(vec![
        runtime.column_from_slice(&[1.0_f32, 2.0, 3.0]).expect("first"),
        runtime.column_from_slice(&[4.0_f32, 5.0, 6.0]).expect("second"),
    ])
    .expect("table");
    let synchronizations = Arc::new(AtomicUsize::new(0));
    let export = table_export_with_lease_backend_for_test(
        &table.try_prepare_device_table_export().expect("prepared table"),
        LeaseBackend::new(TrackingLeaseBackend { synchronizations: Arc::clone(&synchronizations) }),
    )
    .expect("lease backend");

    let matrix = resources.pack_prepared_table::<f32>(&export, MatrixLayout::RowMajor).expect("packed prepared table");
    assert_eq!(matrix.rows(), 3);
    assert_eq!(matrix.columns(), 2);
    assert_eq!(matrix.layout(), MatrixLayout::RowMajor);
    assert_eq!(matrix.binding_id(), resources.binding_id());
    assert_eq!(synchronizations.load(Ordering::SeqCst), 1, "table import must activate one root lease");
}

fn validated_list_pack_entrypoints_preserve_public_shape_layout_and_binding() {
    let (runtime, resources, _reservation) = resources();
    let item = Arc::new(Field::new("item", ArrowDataType::Float32, false));
    let fixed =
        FixedSizeListArray::new(Arc::clone(&item), 2, Arc::new(Float32Array::from(vec![1.0_f32, 2.0, 3.0, 4.0])), None);
    let fixed_schema =
        Arc::new(Schema::new(vec![Field::new("features", ArrowDataType::FixedSizeList(item, 2), false)]));
    let fixed_host = RecordBatch::try_new(Arc::clone(&fixed_schema), vec![Arc::new(fixed)]).expect("fixed host batch");
    let fixed_gpu = GpuRecordBatch::new(
        DataFrame::from_record_batch(&runtime, &fixed_host).expect("fixed GPU frame"),
        fixed_schema,
    )
    .expect("fixed GPU batch");
    let fixed_export = fixed_gpu.try_prepare_fixed_size_list_export(0).expect("fixed validated export");

    let fixed_matrix = resources
        .pack_validated_fixed_size_list::<f32>(&fixed_export, MatrixLayout::RowMajor)
        .expect("direct fixed-list pack");
    assert_eq!(fixed_matrix.rows(), 2);
    assert_eq!(fixed_matrix.columns(), 2);
    assert_eq!(fixed_matrix.layout(), MatrixLayout::RowMajor);
    assert_eq!(fixed_matrix.binding_id(), resources.binding_id());
    assert!(fixed_matrix.is_input_validated());

    let element = Arc::new(Field::new("element", ArrowDataType::Float32, false));
    let lists = ListArray::new(
        Arc::clone(&element),
        OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, 2, 4])),
        Arc::new(Float32Array::from(vec![1.0_f32, 2.0, 3.0, 4.0])),
        None,
    );
    let list_schema = Arc::new(Schema::new(vec![Field::new("features", ArrowDataType::List(element), false)]));
    let list_host = RecordBatch::try_new(Arc::clone(&list_schema), vec![Arc::new(lists)]).expect("list host batch");
    let list_gpu =
        GpuRecordBatch::new(DataFrame::from_record_batch(&runtime, &list_host).expect("list GPU frame"), list_schema)
            .expect("list GPU batch");
    let list_export = list_gpu.try_prepare_uniform_list_export(0).expect("uniform validated export");

    let list_matrix = resources
        .pack_validated_uniform_list::<f32>(&list_export, MatrixLayout::ColumnMajor)
        .expect("direct uniform-list pack");
    assert_eq!(list_matrix.rows(), 2);
    assert_eq!(list_matrix.columns(), 2);
    assert_eq!(list_matrix.layout(), MatrixLayout::ColumnMajor);
    assert_eq!(list_matrix.binding_id(), resources.binding_id());
    assert!(list_matrix.is_input_validated());
}

fn float64_prepared_table_packs_and_validates() {
    let (runtime, resources, _reservation) = resources();
    let table = Table::from_columns(vec![
        runtime.column_from_slice(&[1.0_f64, 2.0]).unwrap(),
        runtime.column_from_slice(&[3.0_f64, 4.0]).unwrap(),
    ])
    .unwrap();
    let export = table.try_prepare_device_table_export().unwrap();
    let packed = resources.pack_prepared_table::<f64>(&export, MatrixLayout::RowMajor).unwrap();
    assert_eq!(packed.as_validated_tensor(&resources).unwrap().shape(), &[2, 2]);
    assert_eq!(packed.layout(), MatrixLayout::RowMajor);
    let mismatch = resources.pack_prepared_table::<i8>(&export, MatrixLayout::RowMajor).unwrap_err();
    assert_eq!(mismatch.kind(), ErrorKind::InvalidInput);
    assert_eq!(mismatch.context_value("packed_element"), Some("Float64"));
}

fn integer_list_exports_activate_and_pack_with_their_element() {
    let (runtime, resources, _reservation) = resources();
    let item = Arc::new(Field::new("item", ArrowDataType::Int8, false));
    let fixed = FixedSizeListArray::new(Arc::clone(&item), 2, Arc::new(Int8Array::from(vec![-3_i8, 2, 4, -1])), None);
    let schema = Arc::new(Schema::new(vec![Field::new("features", ArrowDataType::FixedSizeList(item, 2), false)]));
    let host = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(fixed)]).unwrap();
    let frame = DataFrame::from_record_batch(&runtime, &host).unwrap();
    let batch = GpuRecordBatch::new(frame, schema).unwrap();
    let validated = batch.try_prepare_fixed_size_list_export(0).unwrap();
    let lease = resources.activate_validated_fixed_size_list_tensor::<i8>(&validated).unwrap();
    assert_eq!(lease.tensor().shape(), &[2, 2]);
    lease.complete().unwrap().synchronize().unwrap();
    let packed = resources.pack_validated_fixed_size_list::<i8>(&validated, MatrixLayout::RowMajor).unwrap();
    assert!(packed.is_input_validated());
    assert_eq!(packed.as_validated_tensor(&resources).unwrap().shape(), &[2, 2]);

    let item = Arc::new(Field::new("item", ArrowDataType::UInt8, false));
    let lists = ListArray::new(
        Arc::clone(&item),
        OffsetBuffer::new(ScalarBuffer::from(vec![0_i32, 2, 4])),
        Arc::new(UInt8Array::from(vec![3_u8, 2, 4, 1])),
        None,
    );
    let schema = Arc::new(Schema::new(vec![Field::new("features", ArrowDataType::List(item), false)]));
    let host = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(lists)]).unwrap();
    let frame = DataFrame::from_record_batch(&runtime, &host).unwrap();
    let batch = GpuRecordBatch::new(frame, schema).unwrap();
    let validated = batch.try_prepare_uniform_list_export(0).unwrap();
    let lease = resources.activate_validated_uniform_list_tensor::<u8>(&validated).unwrap();
    assert_eq!(lease.tensor().shape(), &[2, 2]);
    lease.complete().unwrap().synchronize().unwrap();
    let packed = resources.pack_validated_uniform_list::<u8>(&validated, MatrixLayout::ColumnMajor).unwrap();
    assert!(packed.is_input_validated());
    assert_eq!(packed.as_validated_tensor(&resources).unwrap().strides(), Some([1, 2].as_slice()));
}

fn brute_force_search_writes_caller_owned_device_buffers() {
    let (runtime, resources, _reservation) = resources();
    let points =
        [0.0_f32, 0.0, 1.0, 0.0, 3.0, 0.0, 6.0, 0.0, 10.0, 0.0, 15.0, 0.0, 21.0, 0.0, 28.0, 0.0, 36.0, 0.0, 45.0, 0.0];
    let data = DeviceBuffer::from_slice(&resources, &points).expect("dataset");
    let matrix = data.as_validated_matrix(&resources, 10, 2).expect("matrix");
    let index = BruteForceIndex::build(&resources, &matrix, DistanceMetric::L2Expanded).expect("build");
    let mut neighbors = DeviceBuffer::<i64>::new(&resources, 30).expect("neighbors");
    let mut distances = DeviceBuffer::<f32>::new(&resources, 30).expect("distances");
    let result = index.search_into(&matrix, 3, &mut neighbors, &mut distances).expect("search");
    assert_eq!(result.n_queries, 10);
    assert_eq!(result.k, 3);
    index.close().expect("close index");
    drop(matrix);

    let neighbors = i64_to_host(&runtime, neighbors);
    let distances = f32_to_host(&runtime, distances);
    assert!(neighbors.iter().all(|neighbor| (0..10).contains(neighbor)));
    assert!(distances.iter().all(|distance| distance.is_finite()));
    assert_eq!(&neighbors[..3], &[0, 1, 2]);
}

fn brute_force_l2_sqrt_is_stable_on_stream_pool() {
    let (runtime, resources, _reservation) = resources();
    let dataset = DeviceBuffer::from_slice(&resources, &[0.0_f32, 0.0, 10.0, 10.0, 3.0, 6.0]).expect("dataset");
    let dataset = dataset.as_validated_matrix(&resources, 3, 2).expect("dataset matrix");
    let query = DeviceBuffer::from_slice(&resources, &[3.0_f32, 4.0]).expect("query");
    let query = query.as_validated_matrix(&resources, 1, 2).expect("query matrix");
    let index = BruteForceIndex::build(&resources, &dataset, DistanceMetric::L2SqrtExpanded).expect("build");
    let expected_distances = [2.0, 5.0, 85.0_f32.sqrt()];

    for run in 1..=100 {
        let mut neighbors = DeviceBuffer::<i64>::new(&resources, 3).expect("neighbors");
        let mut distances = DeviceBuffer::<f32>::new(&resources, 3).expect("distances");
        index
            .search_into(&query, 3, &mut neighbors, &mut distances)
            .unwrap_or_else(|error| panic!("search {run}: {error}"));
        assert_eq!(i64_to_host(&runtime, neighbors), [2, 0, 1], "search {run}");
        assert_eq!(f32_to_host(&runtime, distances), expected_distances, "search {run}");
    }
    index.close().expect("close index");
}

fn brute_force_ranks_equal_norm_near_unit_rows_by_distance() {
    let (runtime, resources, _reservation) = resources();
    let dataset = DeviceBuffer::from_slice(&resources, &[NEAR_UNIT_ROW[0], NEAR_UNIT_ROW[1], 1.0, 0.0]).unwrap();
    let dataset = dataset.as_validated_matrix(&resources, 2, 2).unwrap();
    let query = DeviceBuffer::from_slice(&resources, &[1.0_f32, 0.0]).unwrap();
    let query = query.as_validated_matrix(&resources, 1, 2).unwrap();
    let index = BruteForceIndex::build(&resources, &dataset, DistanceMetric::L2Expanded).unwrap();
    let mut neighbors = DeviceBuffer::<i64>::new(&resources, 2).unwrap();
    let mut distances = DeviceBuffer::<f32>::new(&resources, 2).unwrap();
    index.search_into(&query, 2, &mut neighbors, &mut distances).unwrap();
    index.close().unwrap();

    let distances = f32_to_host(&runtime, distances);
    assert_eq!(i64_to_host(&runtime, neighbors), [1, 0], "distances {distances:?}");
    assert_eq!(distances[0], 0.0);
    assert!((distances[1] - NEAR_UNIT_SQUARED_L2).abs() < 1e-6, "distances {distances:?}");

    let (query_values, rows) = near_unit_64_dataset();
    let values = rows.iter().flatten().copied().collect::<Vec<_>>();
    let dataset = DeviceBuffer::from_slice(&resources, &values).unwrap();
    let dataset = dataset.as_validated_matrix(&resources, rows.len(), query_values.len()).unwrap();
    let query = DeviceBuffer::from_slice(&resources, &query_values).unwrap();
    let query = query.as_validated_matrix(&resources, 1, query_values.len()).unwrap();
    let index = BruteForceIndex::build(&resources, &dataset, DistanceMetric::L2Expanded).unwrap();
    // These distinct rows share the query's float32 norm. Their positive L2
    // distances fall inside the former dimension-scaled self-rounding bound.
    for k in [10, 65] {
        let mut neighbors = DeviceBuffer::<i64>::new(&resources, k).unwrap();
        let mut distances = DeviceBuffer::<f32>::new(&resources, k).unwrap();
        index.search_into(&query, k, &mut neighbors, &mut distances).unwrap();
        let neighbors = i64_to_host(&runtime, neighbors);
        let distances = f32_to_host(&runtime, distances);
        let ids = neighbors.iter().copied().collect::<BTreeSet<_>>();
        assert_eq!(ids.len(), k, "k={k}, neighbors {neighbors:?}");
        assert!((10..20).all(|id| ids.contains(&id)), "k={k}, neighbors {neighbors:?}");
        if k == 10 {
            assert_eq!(ids, (10..20).collect::<BTreeSet<_>>(), "duplicates must precede distinct near rows");
        } else {
            assert!((0..10).all(|id| ids.contains(&id)), "k={k}, neighbors {neighbors:?}");
        }
        for (&id, &distance) in neighbors.iter().zip(&distances) {
            assert!((0..rows.len() as i64).contains(&id), "k={k}, neighbor {id}");
            let expected = squared_l2_oracle(&query_values, &rows[id as usize]);
            assert!(
                (f64::from(distance) - expected).abs() < 1e-6,
                "k={k}, neighbor={id}, distance={distance}, expected={expected}"
            );
        }
    }
    index.close().unwrap();
}

fn offset_dataset_is_used_by_brute_force_and_select_k() {
    let (runtime, resources, _reservation) = resources();
    let data = DeviceBuffer::from_slice(&resources, &[100.0_f32, 101.0, 0.0, 2.0, 1.0, 3.0, 5.0, 7.0])
        .expect("dataset with leading garbage row");
    let dataset = data.as_validated_tensor(&resources, &[3, 2], None, 2 * size_of::<f32>()).expect("offset dataset");
    let queries = DeviceBuffer::from_slice(&resources, &[0.0_f32, 2.0, 5.0, 7.0]).expect("queries");
    let query_matrix = queries.as_validated_matrix(&resources, 2, 2).expect("query matrix");

    let index = BruteForceIndex::build(&resources, &dataset, DistanceMetric::L2Expanded).expect("build");
    let mut neighbors = DeviceBuffer::<i64>::new(&resources, 2).expect("neighbors");
    let mut distances = DeviceBuffer::<f32>::new(&resources, 2).expect("distances");
    index.search_into(&query_matrix, 1, &mut neighbors, &mut distances).expect("search");
    index.close().expect("close index");
    assert_eq!(i64_to_host(&runtime, neighbors), [0, 2]);
    assert!(f32_to_host(&runtime, distances).iter().all(|distance| *distance < 1e-4));

    let mut values = DeviceBuffer::<f32>::new(&resources, 3).expect("selected values");
    let mut positions = DeviceBuffer::<i64>::new(&resources, 3).expect("selected positions");
    select_k_into(&resources, &dataset, 1, true, &mut values, &mut positions).expect("select offset rows");
    assert_eq!(f32_to_host(&runtime, values), [0.0, 1.0, 5.0]);
    assert_eq!(i64_to_host(&runtime, positions), [0, 0, 0]);
}

fn ivf_flat_all_metrics_match_brute_force_when_every_list_is_probed() {
    let (runtime, resources, _reservation) = resources();
    let data = DeviceBuffer::from_slice(
        &resources,
        &[
            1.0_f32, 0.0, 1.1, 0.2, 0.9, 0.4, 0.0, 1.0, 0.2, 0.9, 0.4, 0.8, -1.0, 0.0, -0.9, 0.2, -0.8, 0.4, 0.0, -1.0,
            0.2, -0.9, 0.4, -0.8,
        ],
    )
    .unwrap();
    let queries = DeviceBuffer::from_slice(&resources, &[1.0_f32, 0.05, 0.05, 1.0, -1.0, 0.05]).unwrap();
    let matrix = data.as_validated_matrix(&resources, 12, 2).unwrap();
    let query_matrix = queries.as_validated_matrix(&resources, 3, 2).unwrap();
    for metric in [
        DistanceMetric::L2Expanded,
        DistanceMetric::L2SqrtExpanded,
        DistanceMetric::InnerProduct,
        DistanceMetric::CosineExpanded,
    ] {
        let brute = BruteForceIndex::build(&resources, &matrix, metric).unwrap();
        let mut oracle_ids = DeviceBuffer::<i64>::new(&resources, 9).unwrap();
        let mut oracle_distances = DeviceBuffer::<f32>::new(&resources, 9).unwrap();
        brute.search_into(&query_matrix, 3, &mut oracle_ids, &mut oracle_distances).unwrap();
        let oracle_ids = i64_to_host(&runtime, oracle_ids);
        let oracle_distances = f32_to_host(&runtime, oracle_distances);
        brute.close().unwrap();

        let index = IvfFlatIndex::build(&resources, &matrix, IvfFlatIndexParams::new(metric, 3)).unwrap();
        let mut ids = DeviceBuffer::<i64>::new(&resources, 9).unwrap();
        let mut distances = DeviceBuffer::<f32>::new(&resources, 9).unwrap();
        index
            .search_into(
                &resources,
                &query_matrix,
                3,
                IvfFlatSearchParams { n_probes: 3 },
                None,
                &mut ids,
                &mut distances,
            )
            .unwrap();
        assert_eq!(i64_to_host(&runtime, ids), oracle_ids, "metric {metric:?} recall@3");
        let max_error = f32_to_host(&runtime, distances)
            .iter()
            .zip(oracle_distances.iter())
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f32, f32::max);
        eprintln!("IVF-Flat Float32 {metric:?}: recall@3 9/9, max distance error {max_error}");
        assert!(max_error < 1e-3, "metric {metric:?}: max error {max_error}");
        index.close().unwrap();
    }
}

fn ivf_flat_marks_unprobed_slots_and_rejects_foreign_bindings() {
    let (runtime, resources, _reservation) = resources();
    let data = DeviceBuffer::from_slice(
        &resources,
        &[1.0_f32, 0.0, 1.1, 0.0, 1.2, 0.0, 10.0, 0.0, 10.1, 0.0, 10.2, 0.0, 20.0, 0.0, 20.1, 0.0, 20.2, 0.0],
    )
    .unwrap();
    let queries = DeviceBuffer::from_slice(&resources, &[1.0_f32, 0.0]).unwrap();
    let matrix = data.as_validated_matrix(&resources, 9, 2).unwrap();
    let query_matrix = queries.as_validated_matrix(&resources, 1, 2).unwrap();
    let index =
        IvfFlatIndex::build(&resources, &matrix, IvfFlatIndexParams::new(DistanceMetric::L2Expanded, 3)).unwrap();
    let mut ids = DeviceBuffer::<i64>::new(&resources, 8).unwrap();
    let mut distances = DeviceBuffer::<f32>::new(&resources, 8).unwrap();
    index
        .search_into(&resources, &query_matrix, 8, IvfFlatSearchParams { n_probes: 1 }, None, &mut ids, &mut distances)
        .unwrap();
    let ids = i64_to_host(&runtime, ids);
    let distances = f32_to_host(&runtime, distances);
    assert!(ids.contains(&i64::MAX), "one probed list cannot contain eight of nine rows");
    assert!(ids.iter().zip(distances.iter()).all(|(id, distance)| *id == i64::MAX || distance.is_finite()));
    assert!(ids.iter().zip(distances.iter()).any(|(id, distance)| *id == i64::MAX && distance.is_infinite()));
    let foreign_stream = CudaStream::new().unwrap();
    let foreign_runtime =
        Arc::new(Runtime::builder().with_device(runtime.device()).with_stream(foreign_stream).build().unwrap());
    let foreign_resources = CuvsResources::for_runtime(foreign_runtime).unwrap();
    assert_eq!(
        IvfFlatIndex::build(&foreign_resources, &matrix, IvfFlatIndexParams::new(DistanceMetric::L2Expanded, 3))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    index.close().unwrap();
}

// IVF-Flat and IVF-PQ build their lists by assigning rows to the trained centers through the
// cuTile fused 1-NN kernels for Float32 L2 and cosine data, while search picks the probed list with
// a GEMM. A one-probe search for a dataset row finds that row only when both choose the same list.
fn ivf_single_probe_search_finds_each_wide_row_in_its_blob_list() {
    let (runtime, resources, _reservation) = resources();
    let blobs = 4;
    let rows_per_blob = 80;
    let rows = blobs * rows_per_blob;
    let features = 32;
    let k = 4;
    let points = separated_blob_rows(blobs, rows_per_blob, features);
    let data = DeviceBuffer::from_slice(&resources, &points).unwrap();
    let matrix = data.as_validated_matrix(&resources, rows, features).unwrap();
    let assert_rows_found = |name: &str, metric: DistanceMetric, ids: Vec<i64>, self_first: bool| {
        for (row, neighbors) in ids.chunks_exact(k).enumerate() {
            let blob = row / rows_per_blob;
            assert!(
                neighbors.iter().all(|&id| id != i64::MAX && id as usize / rows_per_blob == blob),
                "{name} {metric:?} row {row} of blob {blob}: neighbors {neighbors:?}"
            );
            if self_first {
                assert_eq!(neighbors[0], row as i64, "{name} {metric:?} row {row}: neighbors {neighbors:?}");
            } else {
                assert!(neighbors.contains(&(row as i64)), "{name} {metric:?} row {row}: neighbors {neighbors:?}");
            }
        }
    };
    for metric in [DistanceMetric::L2Expanded, DistanceMetric::CosineExpanded] {
        let flat = IvfFlatIndex::build(&resources, &matrix, IvfFlatIndexParams::new(metric, blobs as u32)).unwrap();
        let mut ids = DeviceBuffer::<i64>::new(&resources, rows * k).unwrap();
        let mut distances = DeviceBuffer::<f32>::new(&resources, rows * k).unwrap();
        flat.search_into(&resources, &matrix, k, IvfFlatSearchParams { n_probes: 1 }, None, &mut ids, &mut distances)
            .unwrap();
        assert_rows_found("IVF-Flat", metric, i64_to_host(&runtime, ids), true);
        flat.close().unwrap();

        let mut params = IvfPqIndexParams::new(metric, blobs as u32);
        params.pq_dim = features as u32;
        params.kmeans_trainset_fraction = 1.0;
        let pq = IvfPqIndex::build(&resources, &matrix, params).unwrap();
        let mut ids = DeviceBuffer::<i64>::new(&resources, rows * k).unwrap();
        let mut distances = DeviceBuffer::<f32>::new(&resources, rows * k).unwrap();
        pq.search_into(&resources, &matrix, k, IvfPqSearchParams { n_probes: 1 }, None, &mut ids, &mut distances)
            .unwrap();
        assert_rows_found("IVF-PQ", metric, i64_to_host(&runtime, ids), false);
        pq.close().unwrap();
    }
}

#[test]
fn ivf_pq_metrics_recall_against_brute_force_and_mark_missing_slots() {
    let (runtime, resources, _reservation) = resources();
    let rows = 320;
    let dimensions = 8;
    let points = (0..rows)
        .flat_map(|row| {
            (0..dimensions).map(move |dim| {
                let group = row / 40;
                let mut hash = (row as u32 + 1).wrapping_mul(0x9e3779b9) ^ (dim as u32 + 1).wrapping_mul(0x85ebca6b);
                hash ^= hash >> 16;
                hash = hash.wrapping_mul(0x7feb352d);
                hash ^= hash >> 15;
                let noise = (hash % 1001) as f32 / 500.0 - 1.0;
                let norm = 0.4 + (row % 9) as f32 * 0.35;
                norm * (if dim == group { 3.0 } else { 0.0 } + noise)
            })
        })
        .collect::<Vec<_>>();
    let query_points = [0_usize, 41, 82, 123, 164, 205, 246, 287]
        .into_iter()
        .flat_map(|row| points[row * dimensions..(row + 1) * dimensions].iter().copied())
        .collect::<Vec<_>>();
    let data = DeviceBuffer::from_slice(&resources, &points).unwrap();
    let queries = DeviceBuffer::from_slice(&resources, &query_points).unwrap();
    let matrix = data.as_validated_matrix(&resources, rows, dimensions).unwrap();
    let query_matrix = queries.as_validated_matrix(&resources, 8, dimensions).unwrap();
    let k = 5;
    for metric in [
        DistanceMetric::L2Expanded,
        DistanceMetric::L2SqrtExpanded,
        DistanceMetric::InnerProduct,
        DistanceMetric::CosineExpanded,
    ] {
        let brute = BruteForceIndex::build(&resources, &matrix, metric).unwrap();
        let mut oracle = DeviceBuffer::<i64>::new(&resources, 8 * k).unwrap();
        let mut oracle_distances = DeviceBuffer::<f32>::new(&resources, 8 * k).unwrap();
        brute.search_into(&query_matrix, k, &mut oracle, &mut oracle_distances).unwrap();
        let oracle = i64_to_host(&runtime, oracle);
        if metric == DistanceMetric::InnerProduct {
            assert_ne!(oracle[0], 0, "varied norms must change inner-product ranking");
        } else {
            assert_eq!(oracle[0], 0, "the exact query row must rank first for distance metrics");
        }
        let exact_distances = f32_to_host(&runtime, oracle_distances);
        brute.close().unwrap();
        let mut params = IvfPqIndexParams::new(metric, 8);
        params.pq_dim = 8;
        params.kmeans_trainset_fraction = 1.0;
        let index = IvfPqIndex::build(&resources, &matrix, params).unwrap();
        let mut ids = DeviceBuffer::<i64>::new(&resources, 8 * k).unwrap();
        let mut distances = DeviceBuffer::<f32>::new(&resources, 8 * k).unwrap();
        index
            .search_into(
                &resources,
                &query_matrix,
                k,
                IvfPqSearchParams { n_probes: 8 },
                None,
                &mut ids,
                &mut distances,
            )
            .unwrap();
        let ids = i64_to_host(&runtime, ids);
        let distances = f32_to_host(&runtime, distances);
        let recall = ids
            .chunks_exact(k)
            .zip(oracle.chunks_exact(k))
            .map(|(actual, expected)| actual.iter().filter(|id| expected.contains(id)).count())
            .sum::<usize>();
        assert!(recall >= 28, "{metric:?} recall@{k} = {recall}/{}, threshold 28/40", 8 * k);
        assert!(distances.iter().all(|distance| distance.is_finite()));
        let max_error = ids
            .iter()
            .zip(&distances)
            .enumerate()
            .map(|(position, (&id, &distance))| {
                let query = &query_points[position / k * dimensions..(position / k + 1) * dimensions];
                let row = &points[id as usize * dimensions..(id as usize + 1) * dimensions];
                (distance - integer_distance(metric, query, row)).abs()
            })
            .fold(0.0_f32, f32::max);
        eprintln!("IVF-PQ Float32 {metric:?}: recall@{k} {recall}/40, max distance error {max_error}");
        for (((actual_ids, actual_distances), expected_ids), expected_distances) in ids
            .chunks_exact(k)
            .zip(distances.chunks_exact(k))
            .zip(oracle.chunks_exact(k))
            .zip(exact_distances.chunks_exact(k))
        {
            for (&id, &distance) in actual_ids.iter().zip(actual_distances) {
                if let Some(position) = expected_ids.iter().position(|&expected_id| expected_id == id) {
                    let exact = expected_distances[position];
                    let error = (distance - exact).abs();
                    let tolerance = if metric == DistanceMetric::CosineExpanded {
                        0.03 + 0.1 * exact.abs()
                    } else {
                        1.5 + 0.3 * exact.abs()
                    };
                    assert!(
                        error <= tolerance,
                        "{metric:?} id {id}: approximate {distance}, exact {exact}, error {error}, tolerance {tolerance}"
                    );
                }
            }
        }
        let foreign_stream = CudaStream::new().unwrap();
        let foreign_runtime =
            Arc::new(Runtime::builder().with_device(runtime.device()).with_stream(foreign_stream).build().unwrap());
        let foreign = CuvsResources::for_runtime(foreign_runtime).unwrap();
        assert_eq!(IvfPqIndex::build(&foreign, &matrix, params).unwrap_err().kind(), ErrorKind::InvalidInput);
        index.close().unwrap();
    }
    let mut params = IvfPqIndexParams::new(DistanceMetric::CosineExpanded, 8);
    params.pq_dim = 8;
    params.kmeans_trainset_fraction = 0.5;
    // Half of 320 rows trains 160 vectors per subspace, fewer than the 256 entries of an 8-bit codebook.
    assert_eq!(IvfPqIndex::build(&resources, &matrix, params).unwrap_err().kind(), ErrorKind::InvalidInput);
    params.kmeans_trainset_fraction = 1.0;
    let index = IvfPqIndex::build(&resources, &matrix, params).unwrap();
    let mut ids = DeviceBuffer::<i64>::new(&resources, 640).unwrap();
    let mut distances = DeviceBuffer::<f32>::new(&resources, 640).unwrap();
    index
        .search_into(&resources, &query_matrix, 80, IvfPqSearchParams { n_probes: 1 }, None, &mut ids, &mut distances)
        .unwrap();
    let ids = i64_to_host(&runtime, ids);
    let distances = f32_to_host(&runtime, distances);
    assert!(ids.iter().zip(&distances).any(|(id, distance)| *id == i64::MAX && *distance == f32::INFINITY));
    assert!(ids.iter().zip(&distances).all(|(id, distance)| *id == i64::MAX || distance.is_finite()));
    index.close().unwrap();
}

fn cagra_metrics_and_nn_descent_search_a_padded_dataset() {
    let (runtime, resources, _reservation) = resources();
    let rows = 512;
    let dimensions = 8;
    let points = (0..rows)
        .flat_map(|row| {
            (0..dimensions).map(move |dim| {
                let cluster = (row / 64) as f32;
                1.0 + if dim == row / 64 {
                    4.0 + row as f32 * 0.003
                } else if dim == (row / 64 + 1) % dimensions {
                    (row % 64) as f32 * 0.2
                } else {
                    (row % 17) as f32 * 0.011 + cluster * 0.01
                }
            })
        })
        .collect::<Vec<f32>>();
    let samples = [1_usize, 70, 140, 210, 280, 350, 420, 490];
    let queries = samples
        .iter()
        .flat_map(|row| points[row * dimensions..(row + 1) * dimensions].iter().copied())
        .collect::<Vec<_>>();
    let data = DeviceBuffer::from_slice(&resources, &points).unwrap();
    let query_data = DeviceBuffer::from_slice(&resources, &queries).unwrap();
    let matrix = data.as_validated_matrix(&resources, rows, dimensions).unwrap();
    let query_matrix = query_data.as_validated_matrix(&resources, samples.len(), dimensions).unwrap();
    for metric in [DistanceMetric::L2Expanded, DistanceMetric::InnerProduct, DistanceMetric::CosineExpanded] {
        let brute = BruteForceIndex::build(&resources, &matrix, metric).unwrap();
        let mut exact_ids = DeviceBuffer::<i64>::new(&resources, samples.len()).unwrap();
        let mut exact_distances = DeviceBuffer::<f32>::new(&resources, samples.len()).unwrap();
        brute.search_into(&query_matrix, 1, &mut exact_ids, &mut exact_distances).unwrap();
        let exact_ids = i64_to_host(&runtime, exact_ids);
        let exact_distances = f32_to_host(&runtime, exact_distances);
        brute.close().unwrap();
        let mut build = CagraIndexParams::new(metric);
        build.graph_degree = 16;
        build.intermediate_graph_degree = 32;
        let index = CagraIndex::build(&resources, &matrix, build).unwrap();
        assert!(
            resources._coverage.usage().unwrap().iter().any(|usage| usage.peak_bytes > 0),
            "CAGRA graph build must charge a RAFT pool stream to the query domain"
        );
        let mut ids = DeviceBuffer::<i64>::new(&resources, samples.len()).unwrap();
        let mut distances = DeviceBuffer::<f32>::new(&resources, samples.len()).unwrap();
        index
            .search_into(&resources, &query_matrix, 1, CagraSearchParams::default(), None, &mut ids, &mut distances)
            .unwrap();
        let ids = i64_to_host(&runtime, ids);
        let distances = f32_to_host(&runtime, distances);
        let recall = ids.iter().zip(&exact_ids).filter(|(actual, expected)| actual == expected).count();
        let max_error = distances
            .iter()
            .zip(&exact_distances)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f32, f32::max);
        eprintln!("CAGRA {metric:?}: recall@1 {recall}/{}, max distance error {max_error}", samples.len());
        assert!(recall >= 6, "{metric:?} recall@1 {recall}/{}", samples.len());
        assert!(max_error < 0.05, "{metric:?} max error {max_error}");
        index.close().unwrap();
    }
    let mut build = CagraIndexParams::new(DistanceMetric::L2Expanded);
    build.graph_degree = 16;
    build.intermediate_graph_degree = 32;
    build.build_algo = CagraBuildAlgo::NnDescent;
    let index = CagraIndex::build(&resources, &matrix, build).unwrap();
    let mut ids = DeviceBuffer::<i64>::new(&resources, samples.len()).unwrap();
    let mut distances = DeviceBuffer::<f32>::new(&resources, samples.len()).unwrap();
    index
        .search_into(&resources, &query_matrix, 1, CagraSearchParams::default(), None, &mut ids, &mut distances)
        .unwrap();
    assert!(i64_to_host(&runtime, ids).iter().all(|id| (0..rows as i64).contains(id)));
    let k = 256;
    let mut wide_ids = DeviceBuffer::<i64>::new(&resources, samples.len() * k).unwrap();
    let mut wide_distances = DeviceBuffer::<f32>::new(&resources, samples.len() * k).unwrap();
    index
        .search_into(
            &resources,
            &query_matrix,
            k,
            CagraSearchParams { itopk_size: k, max_iterations: 1, ..CagraSearchParams::default() },
            None,
            &mut wide_ids,
            &mut wide_distances,
        )
        .unwrap();
    let wide_ids = i64_to_host(&runtime, wide_ids);
    let wide_distances = f32_to_host(&runtime, wide_distances);
    assert!(wide_ids.contains(&i64::MAX), "bounded CAGRA traversal must expose missing slots");
    for (id, distance) in wide_ids.into_iter().zip(wide_distances) {
        if id == i64::MAX {
            assert!(distance.is_infinite());
        } else {
            assert!((0..rows as i64).contains(&id));
            assert!(distance.is_finite());
        }
    }
    let foreign_stream = CudaStream::new().unwrap();
    let foreign_runtime =
        Arc::new(Runtime::builder().with_device(runtime.device()).with_stream(foreign_stream).build().unwrap());
    let foreign = CuvsResources::for_runtime(foreign_runtime).unwrap();
    assert_eq!(CagraIndex::build(&foreign, &matrix, build).unwrap_err().kind(), ErrorKind::InvalidInput);
    index.close().unwrap();
}

fn cagra_owns_a_padded_copy_for_unaligned_device_rows() {
    let (runtime, resources, _reservation) = resources();
    let rows = 512;
    let dimensions = 7;
    let points = (0..rows)
        .flat_map(|row| (0..dimensions).map(move |dim| (row == dim) as u8 as f32 + row as f32 * 0.01))
        .collect::<Vec<_>>();
    let data = DeviceBuffer::from_slice(&resources, &points).unwrap();
    let dataset = data.as_validated_matrix(&resources, rows, dimensions).unwrap();
    let mut build = CagraIndexParams::new(DistanceMetric::L2Expanded);
    build.graph_degree = 16;
    build.intermediate_graph_degree = 32;
    let index = CagraIndex::build(&resources, &dataset, build).unwrap();
    let query = DeviceBuffer::from_slice(&resources, &points[0..dimensions]).unwrap();
    let queries = query.as_validated_matrix(&resources, 1, dimensions).unwrap();
    let mut neighbors = DeviceBuffer::<i64>::new(&resources, 1).unwrap();
    let mut distances = DeviceBuffer::<f32>::new(&resources, 1).unwrap();
    index
        .search_into(&resources, &queries, 1, CagraSearchParams::default(), None, &mut neighbors, &mut distances)
        .unwrap();
    assert_eq!(i64_to_host(&runtime, neighbors), [0]);
    assert!(f32_to_host(&runtime, distances)[0] < 1e-4);
    index.close().unwrap();
}

/// Points spread over the unit cube. Separate clusters would leave the CAGRA
/// graph disconnected, and a search could not reach the nearest rows.
fn scattered_points(rows: usize, dimensions: usize) -> Vec<f32> {
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    (0..rows * dimensions)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1_u32 << 24) as f32
        })
        .collect()
}

/// Copies row-major `points` into a matrix of the runtime's allocation scope.
fn pack_points(runtime: &Runtime, resources: &CuvsResources, points: &[f32], dimensions: usize) -> OwnedMatrix<f32> {
    let columns = (0..dimensions)
        .map(|dim| {
            let column = points.iter().skip(dim).step_by(dimensions).copied().collect::<Vec<_>>();
            runtime.column_from_slice(&column).unwrap()
        })
        .collect::<Vec<_>>();
    let table = Table::from_columns(columns).unwrap();
    let export = table.try_prepare_device_table_export().unwrap();
    resources.pack_prepared_table::<f32>(&export, MatrixLayout::RowMajor).unwrap()
}

/// Builds an index in a cache scope, then searches it from four threads that
/// each use their own runtime and query domain.
fn assert_scope_index_serves_concurrent_callers<I: Send + Sync>(
    dimensions: usize,
    build: impl FnOnce(&CuvsResources, OwnedMatrix<f32>) -> I,
    search: impl Fn(&I, &CuvsResources, &ValidatedDeviceTensor<'_, f32>, &mut DeviceBuffer<i64>, &mut DeviceBuffer<f32>)
    + Sync,
    close: impl FnOnce(I),
) {
    const ROWS: usize = 1024;
    const K: usize = 4;
    let points = scattered_points(ROWS, dimensions);
    let device = Runtime::new().unwrap().device();
    let domain = CacheAllocationDomain::new(device, TEST_RESERVATION_LIMIT_BYTES as u64).unwrap();
    let scope = domain.allocation_scope().unwrap();
    let index = {
        let runtime = Arc::new(scope.runtime().clone());
        let resources = CuvsResources::for_runtime(Arc::clone(&runtime)).unwrap();
        let _coverage = resources.stream_pool_coverage(None).unwrap();
        build(&resources, pack_points(&runtime, &resources, &points, dimensions))
    };
    scope.synchronize().unwrap();
    let retained = scope.usage().unwrap();
    assert!(retained.current_bytes > 0);

    std::thread::scope(|threads| {
        for caller in 0..4 {
            let (index, search, points) = (&index, &search, &points);
            threads.spawn(move || {
                let (runtime, resources, _reservation) = resources();
                let samples = (0..16).map(|query| (query * 61 + caller * 7) % ROWS).collect::<Vec<_>>();
                let queries = samples
                    .iter()
                    .flat_map(|row| points[row * dimensions..(row + 1) * dimensions].iter().copied())
                    .collect::<Vec<_>>();
                let query_data = DeviceBuffer::from_slice(&resources, &queries).unwrap();
                let query_matrix = query_data.as_validated_matrix(&resources, samples.len(), dimensions).unwrap();
                let data = DeviceBuffer::from_slice(&resources, points).unwrap();
                let matrix = data.as_validated_matrix(&resources, ROWS, dimensions).unwrap();
                let brute = BruteForceIndex::build(&resources, &matrix, DistanceMetric::L2Expanded).unwrap();
                let mut oracle = DeviceBuffer::<i64>::new(&resources, samples.len() * K).unwrap();
                let mut oracle_distances = DeviceBuffer::<f32>::new(&resources, samples.len() * K).unwrap();
                brute.search_into(&query_matrix, K, &mut oracle, &mut oracle_distances).unwrap();
                let oracle = i64_to_host(&runtime, oracle);
                for _ in 0..8 {
                    let mut ids = DeviceBuffer::<i64>::new(&resources, samples.len() * K).unwrap();
                    let mut distances = DeviceBuffer::<f32>::new(&resources, samples.len() * K).unwrap();
                    search(index, &resources, &query_matrix, &mut ids, &mut distances);
                    let ids = i64_to_host(&runtime, ids);
                    let hits = ids
                        .chunks(K)
                        .zip(oracle.chunks(K))
                        .map(|(ids, oracle)| ids.iter().filter(|id| oracle.contains(id)).count())
                        .sum::<usize>();
                    assert!(hits * 10 >= oracle.len() * 9, "caller {caller} recall {hits}/{}", oracle.len());
                }
                runtime.synchronize().unwrap();
            });
        }
    });

    let after = scope.usage().unwrap();
    assert_eq!(after.current_bytes, retained.current_bytes);
    assert_eq!(after.total_allocations, retained.total_allocations, "search workspace must belong to the caller");
    close(index);
    scope.synchronize().unwrap();
    assert_eq!(scope.usage().unwrap().current_bytes, 0);
}

fn cache_scope_indexes_serve_concurrent_callers() {
    // Eight dimensions store the dataset behind a padded view, seven an owning padded copy.
    for dimensions in [8, 7] {
        assert_scope_index_serves_concurrent_callers(
            dimensions,
            |resources, dataset| {
                let mut params = CagraIndexParams::new(DistanceMetric::L2Expanded);
                params.graph_degree = 16;
                params.intermediate_graph_degree = 32;
                CagraIndex::build_owned(resources, dataset, params).unwrap()
            },
            |index, resources, queries, ids, distances| {
                let params = CagraSearchParams { itopk_size: 128, search_width: 4, ..CagraSearchParams::default() };
                index.search_into(resources, queries, 4, params, None, ids, distances).unwrap();
            },
            |index| index.close().unwrap(),
        );
    }
    assert_scope_index_serves_concurrent_callers(
        8,
        |resources, dataset| {
            let tensor = dataset.as_validated_tensor(resources).unwrap();
            IvfFlatIndex::build(resources, &tensor, IvfFlatIndexParams::new(DistanceMetric::L2Expanded, 8)).unwrap()
        },
        |index, resources, queries, ids, distances| {
            index
                .search_into(resources, queries, 4, IvfFlatSearchParams { n_probes: 8 }, None, ids, distances)
                .unwrap();
        },
        |index| index.close().unwrap(),
    );
    assert_scope_index_serves_concurrent_callers(
        8,
        |resources, dataset| {
            let tensor = dataset.as_validated_tensor(resources).unwrap();
            IvfPqIndex::build(resources, &tensor, IvfPqIndexParams::new(DistanceMetric::L2Expanded, 8)).unwrap()
        },
        |index, resources, queries, ids, distances| {
            index.search_into(resources, queries, 4, IvfPqSearchParams { n_probes: 8 }, None, ids, distances).unwrap();
        },
        |index| index.close().unwrap(),
    );
}

/// Neighbors that an exact scan of the kept rows returns, nearest first.
fn exact_neighbors(points: &[f32], dimensions: usize, query: &[f32], k: usize, keep: &[bool]) -> Vec<i64> {
    let mut rows = points
        .chunks(dimensions)
        .enumerate()
        .filter(|(row, _)| keep[*row])
        .map(|(row, point)| (squared_l2_oracle(query, point), row as i64))
        .collect::<Vec<_>>();
    rows.sort_by(|left, right| left.0.total_cmp(&right.0).then(left.1.cmp(&right.1)));
    rows.into_iter().take(k).map(|(_, row)| row).collect()
}

/// An index with the search and file calls that every ANN type has.
trait StoredIndex: Sized {
    fn build(resources: &CuvsResources, dataset: OwnedMatrix<f32>) -> Self;
    fn save(&self, resources: &CuvsResources, path: &Path) -> cuvs::Result<()>;
    unsafe fn load(resources: &CuvsResources, path: &Path, shape: IndexShape) -> cuvs::Result<Self>;
    fn search(
        &self,
        resources: &CuvsResources,
        queries: &ValidatedDeviceTensor<'_, f32>,
        k: usize,
        filter: Option<&RowFilter<'_>>,
        ids: &mut DeviceBuffer<i64>,
        distances: &mut DeviceBuffer<f32>,
    ) -> cuvs::Result<()>;
}

impl StoredIndex for IvfFlatIndex<f32> {
    fn build(resources: &CuvsResources, dataset: OwnedMatrix<f32>) -> Self {
        let tensor = dataset.as_validated_tensor(resources).unwrap();
        Self::build(resources, &tensor, IvfFlatIndexParams::new(DistanceMetric::L2Expanded, 8)).unwrap()
    }
    fn save(&self, resources: &CuvsResources, path: &Path) -> cuvs::Result<()> {
        self.serialize(resources, path)
    }
    unsafe fn load(resources: &CuvsResources, path: &Path, shape: IndexShape) -> cuvs::Result<Self> {
        unsafe { Self::deserialize(resources, path, shape) }
    }
    fn search(
        &self,
        resources: &CuvsResources,
        queries: &ValidatedDeviceTensor<'_, f32>,
        k: usize,
        filter: Option<&RowFilter<'_>>,
        ids: &mut DeviceBuffer<i64>,
        distances: &mut DeviceBuffer<f32>,
    ) -> cuvs::Result<()> {
        self.search_into(resources, queries, k, IvfFlatSearchParams { n_probes: 8 }, filter, ids, distances).map(|_| ())
    }
}

impl StoredIndex for IvfPqIndex<f32> {
    fn build(resources: &CuvsResources, dataset: OwnedMatrix<f32>) -> Self {
        let tensor = dataset.as_validated_tensor(resources).unwrap();
        Self::build(resources, &tensor, IvfPqIndexParams::new(DistanceMetric::L2Expanded, 8)).unwrap()
    }
    fn save(&self, resources: &CuvsResources, path: &Path) -> cuvs::Result<()> {
        self.serialize(resources, path)
    }
    unsafe fn load(resources: &CuvsResources, path: &Path, shape: IndexShape) -> cuvs::Result<Self> {
        unsafe { Self::deserialize(resources, path, shape) }
    }
    fn search(
        &self,
        resources: &CuvsResources,
        queries: &ValidatedDeviceTensor<'_, f32>,
        k: usize,
        filter: Option<&RowFilter<'_>>,
        ids: &mut DeviceBuffer<i64>,
        distances: &mut DeviceBuffer<f32>,
    ) -> cuvs::Result<()> {
        self.search_into(resources, queries, k, IvfPqSearchParams { n_probes: 8 }, filter, ids, distances).map(|_| ())
    }
}

impl StoredIndex for CagraIndex<'static, f32> {
    fn build(resources: &CuvsResources, dataset: OwnedMatrix<f32>) -> Self {
        let mut params = CagraIndexParams::new(DistanceMetric::L2Expanded);
        params.graph_degree = 16;
        params.intermediate_graph_degree = 32;
        Self::build_owned(resources, dataset, params).unwrap()
    }
    fn save(&self, resources: &CuvsResources, path: &Path) -> cuvs::Result<()> {
        self.serialize(resources, path)
    }
    unsafe fn load(resources: &CuvsResources, path: &Path, shape: IndexShape) -> cuvs::Result<Self> {
        unsafe { Self::deserialize(resources, path, shape) }
    }
    fn search(
        &self,
        resources: &CuvsResources,
        queries: &ValidatedDeviceTensor<'_, f32>,
        k: usize,
        filter: Option<&RowFilter<'_>>,
        ids: &mut DeviceBuffer<i64>,
        distances: &mut DeviceBuffer<f32>,
    ) -> cuvs::Result<()> {
        let params = CagraSearchParams { itopk_size: 128, search_width: 4, ..CagraSearchParams::default() };
        self.search_into(resources, queries, k, params, filter, ids, distances).map(|_| ())
    }
}

/// Searches an index and the index loaded from its file, each in its own
/// cache scope, under filters that keep all, some and fewer than `k` rows.
/// `minimum_recall` is in tenths; 10 requires the exact neighbors.
fn assert_filters_and_files_keep_the_neighbors<I: StoredIndex>(dimensions: usize, minimum_recall: usize) {
    const ROWS: usize = 1024;
    const K: usize = 10;
    let points = scattered_points(ROWS, dimensions);
    let (runtime, resources, _reservation) = resources();
    let domain = CacheAllocationDomain::new(runtime.device(), TEST_RESERVATION_LIMIT_BYTES as u64).unwrap();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("index");
    let shape = IndexShape { rows: ROWS, columns: dimensions };
    let in_scope = |make: &dyn Fn(&Runtime, &CuvsResources) -> cuvs::Result<I>| {
        let scope = domain.allocation_scope().unwrap();
        let index = {
            let runtime = Arc::new(scope.runtime().clone());
            let resources = CuvsResources::for_runtime(Arc::clone(&runtime)).unwrap();
            let _coverage = resources.stream_pool_coverage(None).unwrap();
            make(&runtime, &resources)
        };
        scope.synchronize().unwrap();
        (index, scope)
    };
    let (built, built_scope) =
        in_scope(&|runtime, resources| Ok(I::build(resources, pack_points(runtime, resources, &points, dimensions))));
    let built = built.unwrap();
    built.save(&resources, &path).unwrap();
    let (loaded, loaded_scope) = in_scope(&|_, resources| unsafe { I::load(resources, &path, shape) });
    let loaded = loaded.unwrap();
    assert!(loaded_scope.usage().unwrap().current_bytes > 0, "the loaded index must allocate in its scope");

    let queries = (0..16).map(|query| query * 61).collect::<Vec<_>>();
    let query_points = queries
        .iter()
        .flat_map(|row| points[row * dimensions..(row + 1) * dimensions].iter().copied())
        .collect::<Vec<_>>();
    let query_data = DeviceBuffer::from_slice(&resources, &query_points).unwrap();
    let query_matrix = query_data.as_validated_matrix(&resources, queries.len(), dimensions).unwrap();
    for (label, keep) in [
        ("every third row", (0..ROWS).map(|row| row % 3 == 1).collect::<Vec<_>>()),
        ("four rows", (0..ROWS).map(|row| [0, 31, 32, 1023].contains(&row)).collect()),
        ("no filter", vec![true; ROWS]),
    ] {
        let mask = keep.iter().map(|keep| keep.then_some(true)).collect::<Vec<_>>();
        let mask = runtime.series_opt(&mask).unwrap();
        let export = mask.try_prepare_device_column_export().unwrap();
        let filter = (label != "no filter").then(|| resources.activate_row_filter(&export).unwrap());
        for (origin, index) in [("built", &built), ("loaded", &loaded)] {
            let mut ids = DeviceBuffer::<i64>::new(&resources, queries.len() * K).unwrap();
            let mut distances = DeviceBuffer::<f32>::new(&resources, queries.len() * K).unwrap();
            index
                .search(&resources, &query_matrix, K, filter.as_ref().map(|f| f.filter()), &mut ids, &mut distances)
                .unwrap();
            let mut hits = 0;
            let mut expected = 0;
            for (query, ids) in query_points.chunks(dimensions).zip(i64_to_host(&runtime, ids).chunks(K)) {
                let found = ids.iter().copied().filter(|id| *id != i64::MAX).collect::<Vec<_>>();
                assert!(found.iter().all(|id| keep[*id as usize]), "{origin}, {label}: {found:?}");
                let exact = exact_neighbors(&points, dimensions, query, K, &keep);
                hits += exact.iter().filter(|id| found.contains(id)).count();
                expected += exact.len();
            }
            assert!(hits * 10 >= expected * minimum_recall, "{origin}, {label}: recall {hits}/{expected}");
        }
        if let Some(filter) = filter {
            let _ = filter.complete().unwrap();
        }
    }

    let wrong_shape = IndexShape { rows: ROWS, columns: dimensions + 1 };
    let (rejected, rejected_scope) = in_scope(&|_, resources| unsafe { I::load(resources, &path, wrong_shape) });
    assert_eq!(rejected.err().expect("another shape").kind(), ErrorKind::InvalidInput);
    assert_eq!(rejected_scope.usage().unwrap().current_bytes, 0, "a rejected file must release its memory");

    runtime.synchronize().unwrap();
    drop((built, loaded));
    for scope in [built_scope, loaded_scope] {
        scope.synchronize().unwrap();
        assert_eq!(scope.usage().unwrap().current_bytes, 0);
    }
}

fn filters_and_index_files_keep_the_neighbors() {
    assert_filters_and_files_keep_the_neighbors::<IvfFlatIndex<f32>>(8, 10);
    assert_filters_and_files_keep_the_neighbors::<IvfPqIndex<f32>>(8, 8);
    // Eight dimensions store the dataset behind a padded view, seven an owning padded copy.
    for dimensions in [8, 7] {
        assert_filters_and_files_keep_the_neighbors::<CagraIndex<'static, f32>>(dimensions, 9);
    }
}

/// Every query must receive `k` distinct kept rows, nearest first. The single
/// CTA search has one list layout up to 256 candidates per iteration and
/// another above, and two sorts by list length.
fn filtered_cagra_searches_return_full_sorted_results_with_every_algorithm() {
    const ROWS: usize = 4096;
    const QUERIES: usize = 1024;
    const DIMENSIONS: usize = 8;
    const K: usize = 10;
    let (runtime, resources, _reservation) = resources();
    let points = scattered_points(ROWS, DIMENSIONS);
    let dataset = pack_points(&runtime, &resources, &points, DIMENSIONS);
    let mut params = CagraIndexParams::new(DistanceMetric::L2Expanded);
    params.graph_degree = 16;
    params.intermediate_graph_degree = 32;
    let index = CagraIndex::build_owned(&resources, dataset, params).unwrap();
    let query_data = DeviceBuffer::from_slice(&resources, &points[..QUERIES * DIMENSIONS]).unwrap();
    let queries = query_data.as_validated_matrix(&resources, QUERIES, DIMENSIONS).unwrap();
    for (kept_of, required_recall) in [(2, 98), (8, 95), (1024, 0)] {
        let keep = (0..ROWS).map(|row| row % kept_of == 1).collect::<Vec<_>>();
        let mask = keep.iter().map(|keep| keep.then_some(true)).collect::<Vec<_>>();
        let mask = runtime.series_opt(&mask).unwrap();
        let export = mask.try_prepare_device_column_export().unwrap();
        let filter = resources.activate_row_filter(&export).unwrap();
        let exact = (0..QUERIES)
            .map(|query| {
                let query = &points[query * DIMENSIONS..(query + 1) * DIMENSIONS];
                exact_neighbors(&points, DIMENSIONS, query, K, &keep)
            })
            .collect::<Vec<_>>();
        for (search_algo, itopk_size, search_width) in [
            (CagraSearchAlgo::SingleCta, 128, 1),
            (CagraSearchAlgo::SingleCta, 256, 4),
            (CagraSearchAlgo::SingleCta, 512, 4),
            (CagraSearchAlgo::SingleCta, 256, 32),
            // A list of 32 is too short for one of eight rows unless the search widens it.
            (CagraSearchAlgo::Auto, 32, 1),
            (CagraSearchAlgo::MultiCta, 128, 1),
            (CagraSearchAlgo::MultiKernel, 256, 4),
        ] {
            let context = format!("one of {kept_of} rows, {search_algo:?}, itopk {itopk_size}, width {search_width}");
            let params = CagraSearchParams { itopk_size, search_width, search_algo, max_iterations: 0 };
            let mut ids = DeviceBuffer::<i64>::new(&resources, QUERIES * K).unwrap();
            let mut distances = DeviceBuffer::<f32>::new(&resources, QUERIES * K).unwrap();
            index
                .search_into(&resources, &queries, K, params, Some(filter.filter()), &mut ids, &mut distances)
                .unwrap_or_else(|error| panic!("{context}: {error}"));
            let (ids, distances) = (i64_to_host(&runtime, ids), f32_to_host(&runtime, distances));
            let mut hits = 0;
            for ((ids, distances), exact) in ids.chunks(K).zip(distances.chunks(K)).zip(&exact) {
                let found = ids.iter().copied().filter(|id| *id != i64::MAX).collect::<Vec<_>>();
                assert!(found.iter().all(|id| keep[*id as usize]), "{context}: {found:?}");
                assert_eq!(found.iter().collect::<BTreeSet<_>>().len(), found.len(), "{context}: {found:?}");
                assert!(distances.is_sorted(), "{context}: {ids:?} {distances:?}");
                hits += exact.iter().filter(|id| found.contains(id)).count();
            }
            let expected = exact.iter().map(Vec::len).sum::<usize>();
            assert!(hits * 100 >= expected * required_recall, "{context}: recall {hits}/{expected}");
        }
        let _ = filter.complete().unwrap();
    }
    index.close().unwrap();
}

fn row_filters_reject_other_shapes_and_bindings() {
    let (runtime, resources, _reservation) = resources();
    let points = scattered_points(64, 8);
    let dataset = pack_points(&runtime, &resources, &points, 8);
    let tensor = dataset.as_validated_tensor(&resources).unwrap();
    let index =
        IvfFlatIndex::build(&resources, &tensor, IvfFlatIndexParams::new(DistanceMetric::L2Expanded, 2)).unwrap();
    let search = |filter: &RowFilter<'_>| {
        let mut ids = DeviceBuffer::<i64>::new(&resources, 64).unwrap();
        let mut distances = DeviceBuffer::<f32>::new(&resources, 64).unwrap();
        index
            .search_into(
                &resources,
                &tensor,
                1,
                IvfFlatSearchParams { n_probes: 2 },
                Some(filter),
                &mut ids,
                &mut distances,
            )
            .expect_err("the filter must be rejected")
    };

    let short = runtime.series_opt(&[Some(true), None]).unwrap();
    let export = short.try_prepare_device_column_export().unwrap();
    let filter = resources.activate_row_filter(&export).unwrap();
    let error = search(filter.filter());
    assert_eq!(error.context_value("filter_rows"), Some("2"));
    assert_eq!(error.context_value("indexed_rows"), Some("64"));
    let _ = filter.complete().unwrap();

    let (foreign_runtime, foreign_resources, _foreign_reservation) = self::resources();
    let foreign = foreign_runtime.series_opt::<bool>(&[None; 64]).unwrap();
    let export = foreign.try_prepare_device_column_export().unwrap();
    let filter = foreign_resources.activate_row_filter(&export).unwrap();
    assert!(search(filter.filter()).context_value("filter_binding_id").is_some());
    let _ = filter.complete().unwrap();

    let dense = runtime.series(&[true; 64]).unwrap();
    let export = dense.try_prepare_device_column_export().unwrap();
    let error = resources.activate_row_filter(&export).expect_err("a column without a mask names no rows");
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
}

/// Builds under allocation limits that grow until the build succeeds. Each
/// failure stops the build at another native allocation.
fn assert_failed_builds_empty_their_scope<I>(
    rows: usize,
    build: impl Fn(&CuvsResources, OwnedMatrix<f32>) -> cuvs::Result<I>,
) {
    const DIMENSIONS: usize = 8;
    let points = scattered_points(rows, DIMENSIONS);
    let device = Runtime::new().unwrap().device();
    let domain = CacheAllocationDomain::new(device, TEST_RESERVATION_LIMIT_BYTES as u64).unwrap();
    // Packing the dataset fits under every limit.
    let mut limit = (4 * points.len() * size_of::<f32>() + 1024) as u64;
    let mut failures = 0;
    loop {
        let scope = domain.allocation_scope_with_limit(limit).unwrap();
        let built = {
            let runtime = Arc::new(scope.runtime().clone());
            let resources = CuvsResources::for_runtime(Arc::clone(&runtime)).unwrap();
            let _coverage = resources.stream_pool_coverage(None).unwrap();
            let dataset = pack_points(&runtime, &resources, &points, DIMENSIONS);
            build(&resources, dataset).map(drop)
        };
        scope.synchronize().unwrap();
        let usage = scope.usage().unwrap();
        assert_eq!(usage.current_allocations, 0, "limit {limit}: {built:?}, {usage:?}");
        match built {
            Ok(()) => break,
            Err(error) => assert_eq!(error.kind(), ErrorKind::OutOfMemory, "{error}"),
        }
        failures += 1;
        limit += (limit / 4).max(64);
    }
    assert!(failures > 1, "the first limits must be too small");
}

#[test]
fn failed_index_builds_empty_their_allocation_scope() {
    assert_failed_builds_empty_their_scope(1024, |resources, dataset| {
        let dataset = dataset.as_validated_tensor(resources)?;
        IvfFlatIndex::build(resources, &dataset, IvfFlatIndexParams::new(DistanceMetric::L2Expanded, 256))
    });
    assert_failed_builds_empty_their_scope(1024, |resources, dataset| {
        let dataset = dataset.as_validated_tensor(resources)?;
        IvfPqIndex::build(resources, &dataset, IvfPqIndexParams::new(DistanceMetric::L2Expanded, 256))
    });
    assert_failed_builds_empty_their_scope(1024, |resources, dataset| {
        let mut params = CagraIndexParams::new(DistanceMetric::L2Expanded);
        params.graph_degree = 16;
        params.intermediate_graph_degree = 32;
        CagraIndex::build_owned(resources, dataset, params)
    });
}

#[test]
fn cagra_failed_build_releases_query_domain_allocations() {
    let (_runtime, resources, reservation) = resources_with_limit(64 * 1024);
    let rows = 512;
    let dimensions = 8;
    let points = (0..rows * dimensions).map(|value| (value % 113) as f32 * 0.1).collect::<Vec<_>>();
    let data = DeviceBuffer::from_slice(&resources, &points).unwrap();
    let dataset = data.as_validated_matrix(&resources, rows, dimensions).unwrap();
    let main_before = reservation.usage().unwrap().current_bytes;
    let pool_before = resources._coverage.usage().unwrap()[0].current_bytes;
    let mut params = CagraIndexParams::new(DistanceMetric::L2Expanded);
    params.graph_degree = 16;
    params.intermediate_graph_degree = 32;
    let error = CagraIndex::build(&resources, &dataset, params).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::OutOfMemory, "{error}");
    assert_eq!(reservation.usage().unwrap().current_bytes, main_before);
    assert_eq!(resources._coverage.usage().unwrap()[0].current_bytes, pool_before);
}

fn pairwise_metrics_match_host_oracles_and_reject_foreign_bindings() {
    let (runtime, resources, _reservation) = resources();
    let x = DeviceBuffer::from_slice(&resources, &[1.0_f32, 0.0, 0.0, 1.0]).unwrap();
    let y = DeviceBuffer::from_slice(&resources, &[1.0_f32, 0.0, 1.0, 1.0]).unwrap();
    let x_tensor = x.as_validated_matrix(&resources, 2, 2).unwrap();
    let y_tensor = y.as_validated_matrix(&resources, 2, 2).unwrap();
    for (metric, expected) in [
        (DistanceMetric::L2Expanded, [0.0_f32, 1.0, 2.0, 1.0]),
        (DistanceMetric::L2SqrtExpanded, [0.0_f32, 1.0, 2.0_f32.sqrt(), 1.0]),
        (DistanceMetric::CosineExpanded, [0.0_f32, 1.0 - 1.0 / 2.0_f32.sqrt(), 1.0, 1.0 - 1.0 / 2.0_f32.sqrt()]),
        (DistanceMetric::InnerProduct, [1.0_f32, 1.0, 0.0, 1.0]),
    ] {
        let mut out = DeviceBuffer::<f32>::new(&resources, 4).unwrap();
        pairwise_distance_into(&resources, &x_tensor, &y_tensor, metric, &mut out).unwrap();
        let max_error = f32_to_host(&runtime, out)
            .into_iter()
            .zip(expected)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f32, f32::max);
        eprintln!("Pairwise Float32 {metric:?}: 4/4 distances, max error {max_error}");
        assert!(max_error < 1e-4, "{metric:?}: max error {max_error}");
    }
    let other_stream = CudaStream::new().unwrap();
    let other_runtime =
        Arc::new(Runtime::builder().with_device(runtime.device()).with_stream(other_stream).build().unwrap());
    let other_resources = CuvsResources::for_runtime(other_runtime).unwrap();
    let mut out = DeviceBuffer::<f32>::new(&resources, 4).unwrap();
    let error = pairwise_distance_into(&other_resources, &x_tensor, &y_tensor, DistanceMetric::L2Expanded, &mut out)
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
}

fn pairwise_l2_expanded_keeps_equal_norm_near_unit_distance() {
    let (runtime, resources, _reservation) = resources();
    let x = DeviceBuffer::from_slice(&resources, &[NEAR_UNIT_ROW[0], NEAR_UNIT_ROW[1], 1.0, 0.0]).unwrap();
    let x = x.as_validated_matrix(&resources, 2, 2).unwrap();
    let y = DeviceBuffer::from_slice(&resources, &[1.0_f32, 0.0]).unwrap();
    let y = y.as_validated_matrix(&resources, 1, 2).unwrap();
    let mut out = DeviceBuffer::<f32>::new(&resources, 2).unwrap();
    pairwise_distance_into(&resources, &x, &y, DistanceMetric::L2Expanded, &mut out).unwrap();

    let out = f32_to_host(&runtime, out);
    assert!((out[0] - NEAR_UNIT_SQUARED_L2).abs() < 1e-6, "distances {out:?}");
    assert_eq!(out[1], 0.0, "distances {out:?}");

    let (query_values, rows) = near_unit_64_dataset();
    let rows = &rows[..20];
    let values = rows.iter().flatten().copied().collect::<Vec<_>>();
    let x = DeviceBuffer::from_slice(&resources, &values).unwrap();
    let x = x.as_validated_matrix(&resources, rows.len(), query_values.len()).unwrap();
    let y = DeviceBuffer::from_slice(&resources, &query_values).unwrap();
    let y = y.as_validated_matrix(&resources, 1, query_values.len()).unwrap();
    let mut out = DeviceBuffer::<f32>::new(&resources, rows.len()).unwrap();
    pairwise_distance_into(&resources, &x, &y, DistanceMetric::L2Expanded, &mut out).unwrap();
    for (row, distance) in rows.iter().zip(f32_to_host(&runtime, out)) {
        let expected = squared_l2_oracle(&query_values, row);
        assert!((f64::from(distance) - expected).abs() < 1e-6, "distance={distance}, expected={expected}");
    }
}

fn batched_top_k_selects_min_and_max_and_validates_boundaries() {
    let (runtime, resources, _reservation) = resources();
    let input = DeviceBuffer::from_slice(&resources, &[4.0_f32, 1.0, 3.0, 2.0, 0.0, 8.0]).unwrap();
    let tensor = input.as_validated_matrix(&resources, 2, 3).unwrap();
    for (select_min, expected_values, expected_positions) in
        [(true, [1.0_f32, 3.0, 0.0, 2.0], [1_i64, 2, 1, 0]), (false, [4.0_f32, 3.0, 8.0, 2.0], [0_i64, 2, 2, 0])]
    {
        let mut values = DeviceBuffer::<f32>::new(&resources, 4).unwrap();
        let mut positions = DeviceBuffer::<i64>::new(&resources, 4).unwrap();
        select_k_into(&resources, &tensor, 2, select_min, &mut values, &mut positions).unwrap();
        assert_eq!(f32_to_host(&runtime, values), expected_values);
        assert_eq!(i64_to_host(&runtime, positions), expected_positions);
    }
    let mut values = DeviceBuffer::<f32>::new(&resources, 2).unwrap();
    let mut positions = DeviceBuffer::<i64>::new(&resources, 2).unwrap();
    assert_eq!(
        select_k_into(&resources, &tensor, 4, true, &mut values, &mut positions).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let foreign_stream = CudaStream::new().unwrap();
    let foreign_runtime =
        Arc::new(Runtime::builder().with_device(runtime.device()).with_stream(foreign_stream).build().unwrap());
    let foreign = CuvsResources::for_runtime(foreign_runtime).unwrap();
    assert_eq!(
        select_k_into(&foreign, &tensor, 1, true, &mut values, &mut positions).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

fn kmeans_model_retains_fitted_params_and_device_centroids() {
    let (runtime, resources, _reservation) = resources();
    let values =
        [0.0_f32, 0.0, 0.0, 1.0, 1.0, 0.0, 10.0, 10.0, 10.0, 11.0, 11.0, 10.0, -10.0, 10.0, -10.0, 11.0, -9.0, 10.0];
    let data = DeviceBuffer::from_slice(&resources, &values).expect("data");
    let matrix = data.as_validated_matrix(&resources, 9, 2).expect("matrix");
    let initial =
        DeviceBuffer::from_slice(&resources, &[0.0_f32, 0.0, 10.0, 10.0, -10.0, 10.0]).expect("initial centroids");
    let mut params = KMeansParams::new(3);
    params.init = KMeansInit::Array;
    params.tolerance = 1e-6;
    let model = KMeansModel::fit(&resources, &matrix, params, Some(initial)).expect("fit");
    let mut labels = DeviceBuffer::<i32>::new(&resources, 9).expect("labels");
    let prediction = model.predict_into(&matrix, &mut labels).expect("predict");
    assert_eq!(prediction.rows, 9);
    assert!(prediction.inertia.is_finite());
    assert!(model.fit_result().inertia.is_finite());
    assert!(model.fit_result().n_iter > 0);
    drop(matrix);

    let labels = i32_to_host(&runtime, labels);
    for cluster in labels.as_chunks::<3>().0 {
        assert_eq!(cluster[0], cluster[1]);
        assert_eq!(cluster[1], cluster[2]);
    }
}

fn kmeans_supports_l2_sqrt_expanded_metric() {
    let (_runtime, resources, _reservation) = resources();
    let data = DeviceBuffer::from_slice(&resources, &[0.0_f32, 0.0, 1.0, 1.0, 10.0, 10.0, 11.0, 11.0]).expect("data");
    let matrix = data.as_validated_matrix(&resources, 4, 2).expect("matrix");
    let initial = DeviceBuffer::from_slice(&resources, &[0.0_f32, 0.0, 10.0, 10.0]).expect("initial centroids");
    let mut params = KMeansParams::new(2);
    params.init = KMeansInit::Array;
    params.metric = KMeansMetric::L2SqrtExpanded;

    let model = KMeansModel::fit(&resources, &matrix, params, Some(initial)).expect("fit L2SqrtExpanded");
    assert_eq!(model.params().metric, KMeansMetric::L2SqrtExpanded);
    assert!(model.fit_result().inertia.is_finite());
}

fn pca_packs_prepared_table_and_returns_device_dataframe() {
    let (runtime, resources, _reservation) = resources();
    let rows = 6;
    let columns = 3;
    let table = Table::from_columns(vec![
        runtime.column_from_slice(&[1.0_f32, 4.0, 2.0, 3.0, -1.0, 3.5]).expect("first"),
        runtime.column_from_slice(&[2.0_f32, 5.0, 1.0, 6.0, 0.5, 5.0]).expect("second"),
        runtime.column_from_slice(&[3.0_f32, 6.0, 4.0, 5.0, 2.0, 6.5]).expect("third"),
    ])
    .expect("table");
    let export = table.try_prepare_device_table_export().expect("prepared table");
    let mut input =
        resources.pack_prepared_table::<f32>(&export, MatrixLayout::ColumnMajor).expect("column-major packed input");
    let params = PcaParams::new(2);
    let mut outputs = PcaOutputBuffers::new(&resources, rows, columns, 2).expect("outputs");
    let fit = fit_transform_owned(&resources, &mut input, &params, &mut outputs).expect("fit transform");
    assert_eq!(fit.rows(), rows);
    assert_eq!(fit.columns(), columns);
    assert_eq!(fit.n_components(), 2);

    drop(export);
    let source_columns = table.into_columns().expect("source columns");
    let source_values =
        source_columns.iter().map(|column| column.to_vec::<f32>().expect("source values")).collect::<Vec<_>>();
    assert_eq!(source_values[0], [1.0_f32, 4.0, 2.0, 3.0, -1.0, 3.5]);
    assert_eq!(source_values[1], [2.0_f32, 5.0, 1.0, 6.0, 0.5, 5.0]);
    assert_eq!(source_values[2], [3.0_f32, 6.0, 4.0, 5.0, 2.0, 6.5]);

    let same_flat_len_wrong_shape =
        PcaOutputBuffers::new(&resources, 4, columns, 3).expect("same-cardinality mismatched outputs");
    let error = same_flat_len_wrong_shape
        .into_transformed_dataframe(fit)
        .expect_err("a fit token must validate every output dimension, not only the transformed flat length");
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert!(error.message().contains("components"));

    let uninitialized = PcaOutputBuffers::new(&resources, rows, columns, 2).expect("uninitialized outputs");
    let error = uninitialized
        .into_transformed_dataframe(fit)
        .expect_err("unvalidated PCA buffers must not be adopted as a transformed dataframe");
    assert_eq!(error.kind(), ErrorKind::InvalidState);

    let transformed = outputs.into_transformed_dataframe(fit).expect("transformed dataframe");
    assert_eq!(transformed.num_rows(), rows);
    assert_eq!(transformed.num_columns(), 2);
    assert_eq!(transformed.column_names(), ["component_0", "component_1"]);
    for column in transformed.iter_series() {
        assert_eq!(column.expect("transformed column").placement(), runtime.placement());
    }
}

fn float32_device_buffers_reject_non_finite_native_inputs() {
    let (_runtime, resources, _reservation) = resources();
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let error = DeviceBuffer::from_slice(&resources, &[0.0_f32, value])
            .expect_err("non-finite Float32 input must be rejected before device allocation");
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(error.message().contains("finite"));
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(DeviceBuffer::from_slice(&resources, &[value]).unwrap_err().kind(), ErrorKind::InvalidInput);
    }
}

fn float64_pairwise_metrics_match_host_oracle_and_output_type() {
    let (_runtime, resources, _reservation) = resources();
    let x = [1.0_f64, 2.0, -3.0, 4.0, 2.0, 1.0];
    let y = [2.0_f64, 1.0, 5.0, -2.0];
    let x_data = DeviceBuffer::from_slice(&resources, &x).unwrap();
    let y_data = DeviceBuffer::from_slice(&resources, &y).unwrap();
    let x_tensor = x_data.as_validated_matrix(&resources, 3, 2).unwrap();
    let y_tensor = y_data.as_validated_matrix(&resources, 2, 2).unwrap();
    for metric in [
        DistanceMetric::L2Expanded,
        DistanceMetric::L2SqrtExpanded,
        DistanceMetric::CosineExpanded,
        DistanceMetric::InnerProduct,
    ] {
        let mut out = DeviceBuffer::<f64>::new(&resources, 6).unwrap();
        pairwise_distance_into(&resources, &x_tensor, &y_tensor, metric, &mut out).unwrap();
        let column = out.into_column().unwrap();
        assert_eq!(column.data_type().unwrap().id(), TypeId::Float64);
        let mut max_error = 0.0_f64;
        for (row, actual) in column.to_vec::<f64>().unwrap().into_iter().enumerate() {
            let a = &x[row / 2 * 2..row / 2 * 2 + 2];
            let b = &y[row % 2 * 2..row % 2 * 2 + 2];
            let dot = a[0] * b[0] + a[1] * b[1];
            let squared = (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2);
            let expected = match metric {
                DistanceMetric::L2Expanded => squared,
                DistanceMetric::L2SqrtExpanded => squared.sqrt(),
                DistanceMetric::CosineExpanded => {
                    1.0 - dot / ((a[0].powi(2) + a[1].powi(2)) * (b[0].powi(2) + b[1].powi(2))).sqrt()
                },
                DistanceMetric::InnerProduct => dot,
            };
            max_error = max_error.max((actual - expected).abs());
            assert!((actual - expected).abs() < 1e-10, "{metric:?} row {row}: {actual} != {expected}");
        }
        eprintln!("Pairwise Float64 {metric:?}: 6/6 distances, max error {max_error}");
    }
}

fn float64_kmeans_matches_float32_partition_for_both_metrics() {
    let (runtime, resources, _reservation) = resources();
    let values = [0.0_f64, 0.0, 0.0, 1.0, 1.0, 0.0, 20.0, 20.0, 20.0, 21.0, 21.0, 20.0];
    for metric in [KMeansMetric::L2Expanded, KMeansMetric::L2SqrtExpanded] {
        let mut params = KMeansParams::new(2);
        params.init = KMeansInit::Array;
        params.metric = metric;
        let float_data = DeviceBuffer::from_slice(&resources, &values.map(|value| value as f32)).unwrap();
        let float_centroids = DeviceBuffer::from_slice(&resources, &[0.0_f32, 0.0, 20.0, 20.0]).unwrap();
        let float_tensor = float_data.as_validated_matrix(&resources, 6, 2).unwrap();
        let float_model = KMeansModel::fit(&resources, &float_tensor, params.clone(), Some(float_centroids)).unwrap();
        let mut float_labels = DeviceBuffer::<i32>::new(&resources, 6).unwrap();
        float_model.predict_into(&float_tensor, &mut float_labels).unwrap();
        let expected = i32_to_host(&runtime, float_labels);
        eprintln!(
            "KMeans Float32 {metric:?}: labels 6/6 expected partition, inertia {}",
            float_model.fit_result().inertia
        );
        let double_data = DeviceBuffer::from_slice(&resources, &values).unwrap();
        let double_centroids = DeviceBuffer::from_slice(&resources, &[0.0_f64, 0.0, 20.0, 20.0]).unwrap();
        let double_tensor = double_data.as_validated_matrix(&resources, 6, 2).unwrap();
        let double_model = KMeansModel::fit(&resources, &double_tensor, params, Some(double_centroids)).unwrap();
        let mut double_labels = DeviceBuffer::<i32>::new(&resources, 6).unwrap();
        double_model.predict_into(&double_tensor, &mut double_labels).unwrap();
        let actual = i32_to_host(&runtime, double_labels);
        assert_eq!(actual, expected, "{metric:?}");
        assert!(actual[..3].iter().all(|label| *label == actual[0]));
        assert!(actual[3..].iter().all(|label| *label == actual[3]));
        assert_ne!(actual[0], actual[3]);
        eprintln!("KMeans Float64 {metric:?}: labels 6/6 match Float32, inertia {}", double_model.fit_result().inertia);
    }
}

/// Row-major rows of `blobs` separated blobs: rows `b * rows_per_blob..` lie in blob `b`, which is
/// 3.0 on every feature `f` with `f % blobs == b`, plus hashed noise in [-0.5, 0.5] on every feature.
fn separated_blob_rows(blobs: usize, rows_per_blob: usize, features: usize) -> Vec<f32> {
    (0..blobs * rows_per_blob)
        .flat_map(|row| {
            (0..features).map(move |feature| {
                let mut hash =
                    (row as u32 + 1).wrapping_mul(0x9e37_79b9) ^ (feature as u32 + 1).wrapping_mul(0x85eb_ca6b);
                hash ^= hash >> 16;
                hash = hash.wrapping_mul(0x7feb_352d);
                hash ^= hash >> 15;
                let noise = (hash % 1001) as f32 / 1000.0 - 0.5;
                if feature % blobs == row / rows_per_blob { 3.0 + noise } else { noise }
            })
        })
        .collect()
}

// cuVS assigns Float32 L2 rows through its cuTile fused 1-NN kernels on devices with embedded cuTile
// cubins, and computes the fit cost through them only from 16 features on. 18 features use the
// relaxed cuTile layout and 32 the strict one.
fn kmeans_wide_float32_labels_and_inertia_match_host_oracle() {
    let (runtime, resources, _reservation) = resources();
    let blobs = 4;
    let rows_per_blob = 32;
    let rows = blobs * rows_per_blob;
    for features in [18, 32] {
        let points = separated_blob_rows(blobs, rows_per_blob, features);
        let mut means = vec![0.0_f32; blobs * features];
        for (row, values) in points.chunks_exact(features).enumerate() {
            let blob = row / rows_per_blob;
            for (mean, value) in means[blob * features..(blob + 1) * features].iter_mut().zip(values) {
                *mean += value / rows_per_blob as f32;
            }
        }
        let mut expected_labels = Vec::with_capacity(rows);
        let mut expected_inertia = 0.0_f64;
        for values in points.chunks_exact(features) {
            let (label, distance) = means
                .chunks_exact(features)
                .map(|mean| squared_l2_oracle(values, mean))
                .enumerate()
                .min_by(|left, right| left.1.total_cmp(&right.1))
                .expect("at least one centroid");
            expected_labels.push(label as i32);
            expected_inertia += distance;
        }

        let data = DeviceBuffer::from_slice(&resources, &points).unwrap();
        let matrix = data.as_validated_matrix(&resources, rows, features).unwrap();
        let initial = DeviceBuffer::from_slice(&resources, &means).unwrap();
        let mut params = KMeansParams::new(blobs);
        params.init = KMeansInit::Array;
        let model = KMeansModel::fit(&resources, &matrix, params, Some(initial)).unwrap();
        let mut labels = DeviceBuffer::<i32>::new(&resources, rows).unwrap();
        let prediction = model.predict_into(&matrix, &mut labels).unwrap();
        assert_eq!(i32_to_host(&runtime, labels), expected_labels, "{features} features");
        let fit_error = (model.fit_result().inertia - expected_inertia).abs() / expected_inertia;
        let predict_error = (prediction.inertia - expected_inertia).abs() / expected_inertia;
        eprintln!(
            "KMeans Float32 {features} features: labels {rows}/{rows} match the host oracle, inertia relative \
             error fit {fit_error:e}, predict {predict_error:e}"
        );
        // Fit refines the cost in FP32; prediction reports the TF32 assignment distances.
        assert!(
            fit_error < 1e-3,
            "{features} features: fit inertia {} vs {expected_inertia}",
            model.fit_result().inertia
        );
        assert!(
            predict_error < 1e-2,
            "{features} features: predict inertia {} vs {expected_inertia}",
            prediction.inertia
        );
    }
}

fn integer_distance(metric: DistanceMetric, a: &[f32], b: &[f32]) -> f32 {
    let dot = a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let squared = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f32>();
    match metric {
        DistanceMetric::L2Expanded => squared,
        DistanceMetric::L2SqrtExpanded => squared.sqrt(),
        DistanceMetric::InnerProduct => dot,
        DistanceMetric::CosineExpanded => {
            let norm_a = a.iter().map(|x| x * x).sum::<f32>();
            let norm_b = b.iter().map(|x| x * x).sum::<f32>();
            1.0 - dot / (norm_a * norm_b).sqrt()
        },
    }
}

fn integer_ann_evidence<T>(
    element: &str,
    convert: impl Fn(i16) -> T + Copy,
    oracles: &mut Vec<(DistanceMetric, Vec<i64>)>,
) where
    T: CagraElement + IvfElement + Into<f32>,
{
    let (runtime, resources, _reservation) = resources();
    let rows = 512;
    let dimensions = 16;
    let samples = [2_usize, 68, 134, 200, 266, 332, 398, 464];
    let points = (0..rows)
        .flat_map(|row| {
            (0..dimensions).map(move |dim| {
                let cluster = row / 64;
                let mut hash = (row as u32 + 1).wrapping_mul(0x9e37_79b9) ^ (dim as u32 + 1).wrapping_mul(0x85eb_ca6b);
                hash ^= hash >> 16;
                hash = hash.wrapping_mul(0x7feb_352d);
                let noise = (hash % 13) as i16;
                let value = if dim == cluster || dim == cluster + 8 { 32 + noise } else { 2 + noise };
                convert(value)
            })
        })
        .collect::<Vec<_>>();
    let queries = samples
        .iter()
        .flat_map(|&row| points[row * dimensions..(row + 1) * dimensions].iter().copied())
        .collect::<Vec<_>>();
    let floats = points.iter().copied().map(Into::<f32>::into).collect::<Vec<_>>();
    let query_floats = queries.iter().copied().map(Into::<f32>::into).collect::<Vec<_>>();
    let exact_data = oracles.is_empty().then(|| DeviceBuffer::from_slice(&resources, &floats).unwrap());
    let exact_queries = oracles.is_empty().then(|| DeviceBuffer::from_slice(&resources, &query_floats).unwrap());
    let exact_matrix = exact_data.as_ref().map(|data| data.as_validated_matrix(&resources, rows, dimensions).unwrap());
    let exact_query_matrix =
        exact_queries.as_ref().map(|data| data.as_validated_matrix(&resources, samples.len(), dimensions).unwrap());
    let data = DeviceBuffer::from_slice(&resources, &points).unwrap();
    let query_data = DeviceBuffer::from_slice(&resources, &queries).unwrap();
    let matrix = data.as_validated_matrix(&resources, rows, dimensions).unwrap();
    let query_matrix = query_data.as_validated_matrix(&resources, samples.len(), dimensions).unwrap();
    let k = 3;
    let mut failures = Vec::new();
    for metric in [
        DistanceMetric::L2Expanded,
        DistanceMetric::L2SqrtExpanded,
        DistanceMetric::InnerProduct,
        DistanceMetric::CosineExpanded,
    ] {
        let oracle = if let Some((_, oracle)) = oracles.iter().find(|(cached_metric, _)| *cached_metric == metric) {
            oracle.clone()
        } else {
            let brute = BruteForceIndex::build(&resources, exact_matrix.as_ref().unwrap(), metric).unwrap();
            let mut oracle_ids = DeviceBuffer::<i64>::new(&resources, samples.len() * k).unwrap();
            let mut oracle_distances = DeviceBuffer::<f32>::new(&resources, samples.len() * k).unwrap();
            brute.search_into(exact_query_matrix.as_ref().unwrap(), k, &mut oracle_ids, &mut oracle_distances).unwrap();
            let oracle = i64_to_host(&runtime, oracle_ids);
            let oracle_distances = f32_to_host(&runtime, oracle_distances);
            let brute_error = oracle
                .iter()
                .zip(&oracle_distances)
                .enumerate()
                .map(|(position, (&id, &distance))| {
                    let query = &query_floats[position / k * dimensions..(position / k + 1) * dimensions];
                    let row = &floats[id as usize * dimensions..(id as usize + 1) * dimensions];
                    (distance - integer_distance(metric, query, row)).abs()
                })
                .fold(0.0_f32, f32::max);
            eprintln!("BruteForce Float32 {metric:?}: recall@{k} 24/24, max distance error {brute_error}");
            assert!(brute_error < 0.02, "{metric:?}: brute-force oracle mismatch {brute_error}");
            brute.close().unwrap();

            oracles.push((metric, oracle.clone()));
            oracle
        };

        for algorithm in ["IVF-Flat", "IVF-PQ", "CAGRA"] {
            if algorithm == "CAGRA" && metric == DistanceMetric::L2SqrtExpanded {
                continue;
            }
            let mut ids = DeviceBuffer::<i64>::new(&resources, samples.len() * k).unwrap();
            let mut distances = DeviceBuffer::<f32>::new(&resources, samples.len() * k).unwrap();
            let result = match algorithm {
                "IVF-Flat" => {
                    IvfFlatIndex::build(&resources, &matrix, IvfFlatIndexParams::new(metric, 8)).and_then(|index| {
                        let result = index.search_into(
                            &resources,
                            &query_matrix,
                            k,
                            IvfFlatSearchParams { n_probes: 8 },
                            None,
                            &mut ids,
                            &mut distances,
                        );
                        index.close()?;
                        result.map(|_| ())
                    })
                },
                "IVF-PQ" => {
                    let mut params = IvfPqIndexParams::new(metric, 8);
                    params.pq_dim = 16;
                    IvfPqIndex::build(&resources, &matrix, params).and_then(|index| {
                        let result = index.search_into(
                            &resources,
                            &query_matrix,
                            k,
                            IvfPqSearchParams { n_probes: 8 },
                            None,
                            &mut ids,
                            &mut distances,
                        );
                        index.close()?;
                        result.map(|_| ())
                    })
                },
                "CAGRA" => {
                    let mut params = CagraIndexParams::new(metric);
                    params.graph_degree = 16;
                    params.intermediate_graph_degree = 32;
                    CagraIndex::build(&resources, &matrix, params).and_then(|index| {
                        let result = index.search_into(
                            &resources,
                            &query_matrix,
                            k,
                            CagraSearchParams { itopk_size: 128, search_width: 4, ..CagraSearchParams::default() },
                            None,
                            &mut ids,
                            &mut distances,
                        );
                        index.close()?;
                        result.map(|_| ())
                    })
                },
                _ => unreachable!(),
            };
            if let Err(error) = result {
                if algorithm == "IVF-PQ" && metric == DistanceMetric::CosineExpanded {
                    assert_eq!(error.kind(), ErrorKind::Unsupported);
                    assert_eq!(error.context_value("metric"), Some("CosineExpanded"));
                    eprintln!(
                        "{algorithm} {element} {metric:?}: excluded, native integer cosine scores are not distances"
                    );
                    continue;
                }
                eprintln!("{algorithm} {element} {metric:?}: native failure: {error}");
                failures.push(format!("{algorithm} {element} {metric:?}: {error}"));
                continue;
            }
            let ids = i64_to_host(&runtime, ids);
            let distances = f32_to_host(&runtime, distances);
            let recall = ids
                .chunks_exact(k)
                .zip(oracle.chunks_exact(k))
                .map(|(actual, expected)| actual.iter().filter(|id| expected.contains(id)).count())
                .sum::<usize>();
            let mut max_error = 0.0_f32;
            for (query_index, (&id, &actual)) in ids.iter().zip(&distances).enumerate() {
                if id == i64::MAX {
                    continue;
                }
                let row = &floats[id as usize * dimensions..(id as usize + 1) * dimensions];
                let query = &query_floats[query_index / k * dimensions..(query_index / k + 1) * dimensions];
                let expected = integer_distance(metric, query, row);
                max_error = max_error.max((actual - expected).abs());
            }
            let first_expected = integer_distance(
                metric,
                &query_floats[..dimensions],
                &floats[ids[0] as usize * dimensions..(ids[0] as usize + 1) * dimensions],
            );
            eprintln!(
                "{algorithm} {element} {metric:?}: recall@{k} {recall}/{}, max distance error {max_error}, first actual {} expected {first_expected}",
                samples.len() * k,
                distances[0]
            );
            let minimum_recall = match algorithm {
                "IVF-Flat" => 24,
                "IVF-PQ" => 12,
                "CAGRA" => 18,
                _ => unreachable!(),
            };
            let tolerance = if metric == DistanceMetric::CosineExpanded {
                0.12
            } else if algorithm == "IVF-PQ" {
                12.0 + distances.iter().copied().filter(|value| value.is_finite()).map(f32::abs).fold(0.0, f32::max)
                    * 0.3
            } else {
                0.2 + distances.iter().copied().filter(|value| value.is_finite()).map(f32::abs).fold(0.0, f32::max)
                    * 0.005
            };
            if recall < minimum_recall || max_error > tolerance {
                failures.push(format!("{algorithm} {element} {metric:?}: recall {recall}/24 (minimum {minimum_recall}), max error {max_error} (limit {tolerance})"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn integer_cagra_unaligned<T: CagraElement>(convert: impl Fn(i16) -> T + Copy) {
    let (runtime, resources, _reservation) = resources();
    // IVF-PQ graph build trains 256-entry codebooks for up to 32 dimensions.
    let rows = 256;
    let dimensions = 15;
    let points = (0..rows)
        .flat_map(|row| (0..dimensions).map(move |dim| convert((1 + (row * 7 + dim * 13) % 97) as i16)))
        .collect::<Vec<_>>();
    let mut build = CagraIndexParams::new(DistanceMetric::L2Expanded);
    build.graph_degree = 16;
    build.intermediate_graph_degree = 32;
    let short = DeviceBuffer::from_slice(&resources, &points[..(rows - 1) * dimensions]).unwrap();
    let short_matrix = short.as_validated_matrix(&resources, rows - 1, dimensions).unwrap();
    assert_eq!(CagraIndex::build(&resources, &short_matrix, build).unwrap_err().kind(), ErrorKind::InvalidInput);
    let data = DeviceBuffer::from_slice(&resources, &points).unwrap();
    let matrix = data.as_validated_matrix(&resources, rows, dimensions).unwrap();
    let index = CagraIndex::build(&resources, &matrix, build).unwrap();
    let mut neighbors = DeviceBuffer::<i64>::new(&resources, 1).unwrap();
    let mut distances = DeviceBuffer::<f32>::new(&resources, 1).unwrap();
    let query = DeviceBuffer::from_slice(&resources, &points[..dimensions]).unwrap();
    let query_matrix = query.as_validated_matrix(&resources, 1, dimensions).unwrap();
    index
        .search_into(&resources, &query_matrix, 1, CagraSearchParams::default(), None, &mut neighbors, &mut distances)
        .unwrap();
    let id = i64_to_host(&runtime, neighbors)[0];
    assert!(id >= 0 && (id as usize) < rows);
    assert!(f32_to_host(&runtime, distances)[0] < 1e-4);
    index.close().unwrap();
}

#[test]
fn prepared_and_binding_cases() {
    let cases: &[(&str, fn())] = &[
        (
            "resources_bind_the_runtime_stream_and_current_manager",
            resources_bind_the_runtime_stream_and_current_manager,
        ),
        (
            "resources_route_native_allocations_to_a_custom_runtime_memory_resource",
            resources_route_native_allocations_to_a_custom_runtime_memory_resource,
        ),
        (
            "prepared_tensor_completion_and_incomplete_drop_are_safe",
            prepared_tensor_completion_and_incomplete_drop_are_safe,
        ),
        (
            "prepared_completion_retains_owner_until_drop_and_synchronizes_before_release",
            prepared_completion_retains_owner_until_drop_and_synchronizes_before_release,
        ),
        (
            "prepared_completion_without_retained_owner_synchronizes_before_return",
            prepared_completion_without_retained_owner_synchronizes_before_return,
        ),
        (
            "finite_fixed_size_list_witness_activates_validated_tensor",
            finite_fixed_size_list_witness_activates_validated_tensor,
        ),
        (
            "fixed_size_list_witness_rejects_non_finite_child_values",
            fixed_size_list_witness_rejects_non_finite_child_values,
        ),
        (
            "algorithms_reject_same_device_tensors_from_a_different_stream_binding",
            algorithms_reject_same_device_tensors_from_a_different_stream_binding,
        ),
        (
            "validated_packed_tensor_rejects_a_different_memory_resource_binding",
            validated_packed_tensor_rejects_a_different_memory_resource_binding,
        ),
        (
            "prepared_table_ingress_uses_one_root_lease_and_runtime_packing",
            prepared_table_ingress_uses_one_root_lease_and_runtime_packing,
        ),
        (
            "validated_list_pack_entrypoints_preserve_public_shape_layout_and_binding",
            validated_list_pack_entrypoints_preserve_public_shape_layout_and_binding,
        ),
        ("float64_prepared_table_packs_and_validates", float64_prepared_table_packs_and_validates),
        (
            "integer_list_exports_activate_and_pack_with_their_element",
            integer_list_exports_activate_and_pack_with_their_element,
        ),
        (
            "float32_device_buffers_reject_non_finite_native_inputs",
            float32_device_buffers_reject_non_finite_native_inputs,
        ),
    ];
    run_named_cases(cases);
}

#[test]
fn ann_search_cases() {
    let cases: &[(&str, fn())] = &[
        ("cache_scope_indexes_serve_concurrent_callers", cache_scope_indexes_serve_concurrent_callers),
        ("filters_and_index_files_keep_the_neighbors", filters_and_index_files_keep_the_neighbors),
        (
            "filtered_cagra_searches_return_full_sorted_results_with_every_algorithm",
            filtered_cagra_searches_return_full_sorted_results_with_every_algorithm,
        ),
        ("row_filters_reject_other_shapes_and_bindings", row_filters_reject_other_shapes_and_bindings),
        (
            "brute_force_search_writes_caller_owned_device_buffers",
            brute_force_search_writes_caller_owned_device_buffers,
        ),
        ("brute_force_l2_sqrt_is_stable_on_stream_pool", brute_force_l2_sqrt_is_stable_on_stream_pool),
        (
            "brute_force_ranks_equal_norm_near_unit_rows_by_distance",
            brute_force_ranks_equal_norm_near_unit_rows_by_distance,
        ),
        ("offset_dataset_is_used_by_brute_force_and_select_k", offset_dataset_is_used_by_brute_force_and_select_k),
        (
            "ivf_flat_all_metrics_match_brute_force_when_every_list_is_probed",
            ivf_flat_all_metrics_match_brute_force_when_every_list_is_probed,
        ),
        (
            "ivf_flat_marks_unprobed_slots_and_rejects_foreign_bindings",
            ivf_flat_marks_unprobed_slots_and_rejects_foreign_bindings,
        ),
        (
            "ivf_single_probe_search_finds_each_wide_row_in_its_blob_list",
            ivf_single_probe_search_finds_each_wide_row_in_its_blob_list,
        ),
        ("cagra_metrics_and_nn_descent_search_a_padded_dataset", cagra_metrics_and_nn_descent_search_a_padded_dataset),
        ("cagra_owns_a_padded_copy_for_unaligned_device_rows", cagra_owns_a_padded_copy_for_unaligned_device_rows),
    ];
    run_named_cases(cases);
}

#[test]
fn distance_kmeans_pca_cases() {
    let cases: &[(&str, fn())] = &[
        (
            "pairwise_metrics_match_host_oracles_and_reject_foreign_bindings",
            pairwise_metrics_match_host_oracles_and_reject_foreign_bindings,
        ),
        (
            "pairwise_l2_expanded_keeps_equal_norm_near_unit_distance",
            pairwise_l2_expanded_keeps_equal_norm_near_unit_distance,
        ),
        (
            "batched_top_k_selects_min_and_max_and_validates_boundaries",
            batched_top_k_selects_min_and_max_and_validates_boundaries,
        ),
        (
            "kmeans_model_retains_fitted_params_and_device_centroids",
            kmeans_model_retains_fitted_params_and_device_centroids,
        ),
        ("kmeans_supports_l2_sqrt_expanded_metric", kmeans_supports_l2_sqrt_expanded_metric),
        (
            "pca_packs_prepared_table_and_returns_device_dataframe",
            pca_packs_prepared_table_and_returns_device_dataframe,
        ),
        (
            "float64_pairwise_metrics_match_host_oracle_and_output_type",
            float64_pairwise_metrics_match_host_oracle_and_output_type,
        ),
        (
            "float64_kmeans_matches_float32_partition_for_both_metrics",
            float64_kmeans_matches_float32_partition_for_both_metrics,
        ),
        (
            "kmeans_wide_float32_labels_and_inertia_match_host_oracle",
            kmeans_wide_float32_labels_and_inertia_match_host_oracle,
        ),
    ];
    run_named_cases(cases);
}

#[test]
fn integer_ann_metric_evidence() {
    let mut oracles = Vec::new();
    integer_ann_evidence("Int8", |value| value as i8, &mut oracles);
    integer_cagra_unaligned(|value| value as i8);
    integer_ann_evidence("UInt8", |value| value as u8, &mut oracles);
    integer_cagra_unaligned(|value| value as u8);
}
