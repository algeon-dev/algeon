use std::{marker::PhantomData, mem, path::Path, ptr, ptr::NonNull};

use crate::{
    brute_force::{DistanceMetric, KnnSearchOutput, matrix_layout, validate_matrix_binding},
    device::{DeviceBuffer, MatrixLayout, OwnedMatrix, ValidatedDeviceTensor},
    dlpack::DlpackTensor,
    elements::CagraElement,
    error::{Result, check_cuvs, from_cudf, invalid_input, invalid_state, require_nonzero, unsupported},
    index_file::{IndexShape, native_count, native_path},
    params_handle::ParamsHandle,
    resources::CuvsResources,
    row_filter::{NativeRowFilter, RowFilter},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CagraBuildAlgo {
    IvfPq,
    NnDescent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CagraSearchAlgo {
    /// `SingleCta` for a large batch of queries and `MultiCta` for a small one
    /// or for a search with a row filter. Only `MultiCta` widens its candidate
    /// list by the fraction of rows that the filter removes.
    Auto,
    SingleCta,
    MultiCta,
    MultiKernel,
}

#[derive(Debug, Clone, Copy)]
pub struct CagraIndexParams {
    pub metric: DistanceMetric,
    pub graph_degree: usize,
    pub intermediate_graph_degree: usize,
    pub build_algo: CagraBuildAlgo,
}

impl CagraIndexParams {
    pub fn new(metric: DistanceMetric) -> Self {
        Self { metric, graph_degree: 64, intermediate_graph_degree: 128, build_algo: CagraBuildAlgo::IvfPq }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CagraSearchParams {
    pub itopk_size: usize,
    pub search_width: usize,
    pub max_iterations: usize,
    pub search_algo: CagraSearchAlgo,
}

impl Default for CagraSearchParams {
    fn default() -> Self {
        Self { itopk_size: 64, search_width: 1, max_iterations: 0, search_algo: CagraSearchAlgo::Auto }
    }
}

// cagra.cpp:2283-2323 allocates IVF-PQ graph params on create but destroys them
// according to the current build_algo. NN-descent must restore IVF_PQ on every exit.
unsafe extern "C" fn destroy_index_params(params: *mut cuvs_sys::cuvsCagraIndexParams) -> cuvs_sys::cuvsError_t {
    unsafe {
        (*params).build_algo = cuvs_sys::cuvsCagraGraphBuildAlgo::IVF_PQ;
        cuvs_sys::cuvsCagraIndexParamsDestroy(params)
    }
}

struct DatasetHandle(NonNull<cuvs_sys::cuvsDataset>);

impl Drop for DatasetHandle {
    fn drop(&mut self) {
        unsafe {
            let _ = cuvs_sys::cuvsDatasetDestroy(self.0.as_ptr());
        }
    }
}

/// CAGRA index with a device-padded dataset. Native search requires a
/// device-padded index (components/cuvs/cuvs/c/src/neighbors/cagra.cpp:2134).
///
/// Rows already aligned to 16 bytes use a padded view of the dataset, which
/// [`build`](Self::build) borrows and [`build_owned`](Self::build_owned)
/// stores in the index. Other rows use an owning padded copy.
///
/// # Concurrent search
///
/// The index is `Send` and `Sync`. Native search takes `const index&` and one
/// `raft::resources` per call (cagra.hpp:1406-1415, cagra.cpp:945-977); the
/// index has no mutable or lazily computed member, and cosine dataset norms
/// are computed at construction (cagra.hpp:684-689). Search state that outlives
/// a call is either in the caller's resources (the dataset descriptor cache,
/// factory.cuh:174-182) or in the process-wide kernel cache, which is locked
/// (rtcx/algorithm_planner.hpp:21-24). The persistent runner is the exception
/// and stays disabled because [`CagraSearchParams`] does not expose it.
pub struct CagraIndex<'data, T: CagraElement> {
    raw: Option<NonNull<cuvs_sys::cuvsCagraIndex>>,
    // Declared before `storage`, which its padded view can point into.
    dataset: DatasetHandle,
    storage: Option<OwnedMatrix<T>>,
    resources: CuvsResources,
    rows: usize,
    columns: usize,
    _dataset_borrow: PhantomData<&'data T>,
}

// SAFETY: the native index and dataset carry no creator-thread identity. The
// retained build resources are used only to destroy the index, which takes
// `&mut self`, holds the binding extension's execution gate and enters the
// recorded device.
unsafe impl<T: CagraElement> Send for CagraIndex<'_, T> {}
// SAFETY: shared access reaches native code only through `search_into`, which
// reads the index and uses the caller's resources; see "Concurrent search".
unsafe impl<T: CagraElement> Sync for CagraIndex<'_, T> {}

struct NativeCagraIndex {
    raw: NonNull<cuvs_sys::cuvsCagraIndex>,
    dataset: DatasetHandle,
    rows: usize,
    columns: usize,
}

fn row_pitch_is_padded<T>(columns: usize) -> bool {
    columns.is_multiple_of(16 / mem::size_of::<T>())
}

impl<'data, T: CagraElement> CagraIndex<'data, T> {
    /// With [`CagraBuildAlgo::IvfPq`], fails with
    /// [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) before the
    /// native build when the dataset has fewer rows than the IVF-PQ codebook
    /// entries: 256 for up to 32 dimensions, 16 above.
    pub fn build(
        resources: &CuvsResources,
        dataset: &ValidatedDeviceTensor<'data, T>,
        params: CagraIndexParams,
    ) -> Result<Self> {
        let native = Self::build_native(resources, dataset, params, "CagraIndex::build")?;
        Ok(Self::from_native(native, None, resources))
    }

    fn from_native(native: NativeCagraIndex, storage: Option<OwnedMatrix<T>>, resources: &CuvsResources) -> Self {
        Self {
            raw: Some(native.raw),
            dataset: native.dataset,
            storage,
            resources: resources.retain(),
            rows: native.rows,
            columns: native.columns,
            _dataset_borrow: PhantomData,
        }
    }

    fn build_native(
        resources: &CuvsResources,
        dataset: &ValidatedDeviceTensor<'_, T>,
        params: CagraIndexParams,
        operation: &'static str,
    ) -> Result<NativeCagraIndex> {
        validate_matrix_binding(resources, dataset, operation)?;
        if matrix_layout(dataset, operation)? != MatrixLayout::RowMajor {
            return Err(invalid_input(operation, "CAGRA dataset must be contiguous row-major"));
        }
        let rows = dataset.rows()?;
        let columns = dataset.columns()?;
        require_nonzero(rows, operation, "dataset rows")?;
        // A search marks visited nodes in the top bit of their UInt32 index.
        if rows > i32::MAX as usize {
            return Err(invalid_input(operation, "CAGRA graph indices require at most Int32::MAX dataset rows"));
        }
        if params.graph_degree == 0
            || params.graph_degree >= rows
            || params.intermediate_graph_degree <= params.graph_degree
            || params.intermediate_graph_degree >= rows
        {
            return Err(invalid_input(
                operation,
                format!(
                    "graph_degree must be in 1..dataset rows ({rows}) and intermediate_graph_degree must be greater than graph_degree and less than dataset rows"
                ),
            ));
        }
        if params.metric == DistanceMetric::L2SqrtExpanded
            || (params.metric == DistanceMetric::CosineExpanded && params.build_algo == CagraBuildAlgo::NnDescent)
        {
            return Err(invalid_input(operation, "unsupported CAGRA metric and build algorithm combination"));
        }
        if params.build_algo == CagraBuildAlgo::IvfPq {
            // The IVF-PQ graph parameters of ivf_pq.hpp:3405-3436 use 8-bit codes up to 32
            // dimensions and 4-bit codes above, and train on every row below 100,000 rows. Balanced
            // k-means rejects more codebook entries than training rows
            // (kmeans_balanced_build_clusters_impl.cuh:53).
            let codebook_size = if columns <= 32 { 256 } else { 16 };
            if rows < codebook_size {
                return Err(invalid_input(
                    operation,
                    format!(
                        "IVF-PQ graph build of {columns}-dimension rows trains {codebook_size}-entry codebooks and \
                         needs at least {codebook_size} dataset rows, got {rows}; use NN-descent for smaller datasets"
                    ),
                ));
            }
        }
        let parts = dataset.as_tensor().parts();
        let row_pitch_aligned = row_pitch_is_padded::<T>(columns);
        let effective_address = parts.data.as_ptr().wrapping_byte_add(parts.byte_offset).addr();
        if row_pitch_aligned && !effective_address.is_multiple_of(16) {
            // The pinned owning-copy path rejects device input with an already padded row pitch.
            return Err(unsupported(
                operation,
                "CAGRA requires a 16-byte-aligned dataset address when row pitch is padded",
            ));
        }
        resources.with_native(operation, |native| {
            let mut config = ParamsHandle::new(
                cuvs_sys::cuvsCagraIndexParamsCreate,
                destroy_index_params,
                operation,
                "CAGRA params",
            )?;
            unsafe {
                let ptr = config.as_ptr();
                (*ptr).metric = params.metric.raw();
                (*ptr).graph_degree = params.graph_degree;
                (*ptr).intermediate_graph_degree = params.intermediate_graph_degree;
                (*ptr).build_algo = match params.build_algo {
                    CagraBuildAlgo::IvfPq => cuvs_sys::cuvsCagraGraphBuildAlgo::IVF_PQ,
                    CagraBuildAlgo::NnDescent => cuvs_sys::cuvsCagraGraphBuildAlgo::NN_DESCENT,
                };
            }
            let mut tensor = DlpackTensor::from_const(dataset.as_tensor());
            let mut padded = ptr::null_mut();
            // common.hpp:634-644,784-792 rejects an owning copy when the
            // device row width already has the required 16-byte alignment.
            if row_pitch_aligned {
                check_cuvs(operation, || unsafe {
                    cuvs_sys::cuvsDatasetMakePaddedView(native, tensor.as_mut_ptr(), &mut padded)
                })?;
            } else {
                check_cuvs(operation, || unsafe {
                    cuvs_sys::cuvsDatasetMakePadded(
                        native,
                        tensor.as_mut_ptr(),
                        cuvs_sys::cuvsDatasetMemType_t::CUVS_DATASET_MEM_TYPE_DEVICE,
                        &mut padded,
                    )
                })?;
            };
            let padded = DatasetHandle(
                NonNull::new(padded).ok_or_else(|| invalid_state(operation, "cuVS returned a null padded dataset"))?,
            );
            let mut raw = ptr::null_mut();
            check_cuvs(operation, || unsafe { cuvs_sys::cuvsCagraIndexCreate(&mut raw) })?;
            let raw = NonNull::new(raw).ok_or_else(|| invalid_state(operation, "cuVS returned a null CAGRA index"))?;
            let built = check_cuvs(operation, || unsafe {
                cuvs_sys::cuvsCagraBuild(native, config.as_ptr(), padded.0.as_ptr(), raw.as_ptr())
            });
            let closed = config.close(operation);
            if let Err(error) = built.and(closed) {
                unsafe {
                    let _ = cuvs_sys::cuvsCagraIndexDestroy(raw.as_ptr());
                }
                return Err(error);
            }
            Ok(NativeCagraIndex { raw, dataset: padded, rows, columns })
        })
    }

    /// Search outputs are `[queries.rows(), k]`. Missing neighbors have ordinal `i64::MAX`.
    ///
    /// `resources` belongs to the caller and may differ from the build
    /// resources: its runtime owns the queries, the outputs and the search
    /// workspace. Searches with different resources may run at the same time.
    /// Synchronize that runtime before destroying the index.
    ///
    /// Only rows that `filter` keeps are returned. A query with fewer than `k`
    /// reachable kept rows has missing neighbors.
    #[expect(
        clippy::too_many_arguments,
        reason = "native cuVS call parameters are fixed by the FFI signature and stay explicit"
    )]
    pub fn search_into(
        &self,
        resources: &CuvsResources,
        queries: &ValidatedDeviceTensor<'_, T>,
        k: usize,
        params: CagraSearchParams,
        filter: Option<&RowFilter<'_>>,
        neighbors: &mut DeviceBuffer<i64>,
        distances: &mut DeviceBuffer<f32>,
    ) -> Result<KnnSearchOutput> {
        let operation = "CagraIndex::search_into";
        require_nonzero(k, operation, "k")?;
        if k > self.rows
            || k > u32::MAX as usize
            || params.itopk_size < k
            || params.search_width == 0
            || (params.search_algo == CagraSearchAlgo::SingleCta && params.itopk_size > 1024)
        {
            return Err(invalid_input(
                operation,
                "k must not exceed dataset rows or itopk_size; search_width must be positive and single_cta itopk_size must not exceed 1024",
            ));
        }
        if resources.device() != self.resources.device() {
            return Err(invalid_input(operation, "search resources and index must use the same CUDA device")
                .with_context("search_device", resources.device().ordinal())
                .with_context("index_device", self.resources.device().ordinal()));
        }
        validate_matrix_binding(resources, queries, operation)?;
        if matrix_layout(queries, operation)? != MatrixLayout::RowMajor || queries.columns()? != self.columns {
            return Err(invalid_input(
                operation,
                "CAGRA queries must be contiguous row-major with the indexed dimension",
            ));
        }
        let n_queries = queries.rows()?;
        let output_len = n_queries
            .checked_mul(k)
            .ok_or_else(|| invalid_input(operation, "search output element count overflowed usize"))?;
        if neighbors.len() != output_len || distances.len() != output_len {
            return Err(invalid_input(
                operation,
                format!("neighbors and distances must each contain n_queries * k ({output_len}) elements"),
            ));
        }
        let mut neighbors_view = neighbors.as_tensor_mut(resources, &[n_queries, k], None, 0)?;
        let mut distances_view = distances.as_tensor_mut(resources, &[n_queries, k], None, 0)?;
        let search_algo = match params.search_algo {
            CagraSearchAlgo::Auto if filter.is_some() => CagraSearchAlgo::MultiCta,
            search_algo => search_algo,
        };
        let mut filter = NativeRowFilter::new(filter, resources, self.rows, operation)?;
        let raw = self.raw.ok_or_else(|| invalid_state(operation, "the CAGRA index has been closed"))?;
        resources.with_native(operation, |native| {
            let mut config = ParamsHandle::new(
                cuvs_sys::cuvsCagraSearchParamsCreate,
                cuvs_sys::cuvsCagraSearchParamsDestroy,
                operation,
                "CAGRA search params",
            )?;
            unsafe {
                let ptr = config.as_ptr();
                (*ptr).itopk_size = params.itopk_size;
                (*ptr).search_width = params.search_width;
                (*ptr).max_iterations = params.max_iterations;
                (*ptr).algo = match search_algo {
                    CagraSearchAlgo::Auto => cuvs_sys::cuvsCagraSearchAlgo::AUTO,
                    CagraSearchAlgo::SingleCta => cuvs_sys::cuvsCagraSearchAlgo::SINGLE_CTA,
                    CagraSearchAlgo::MultiCta => cuvs_sys::cuvsCagraSearchAlgo::MULTI_CTA,
                    CagraSearchAlgo::MultiKernel => cuvs_sys::cuvsCagraSearchAlgo::MULTI_KERNEL,
                };
            }
            let mut query = DlpackTensor::from_const(queries.as_tensor());
            let mut neighbor = DlpackTensor::from_mut(&mut neighbors_view);
            let mut distance = DlpackTensor::from_mut(&mut distances_view);
            let result = check_cuvs(operation, || unsafe {
                cuvs_sys::cuvsCagraSearch(
                    native,
                    config.as_ptr(),
                    raw.as_ptr(),
                    query.as_mut_ptr(),
                    neighbor.as_mut_ptr(),
                    distance.as_mut_ptr(),
                    filter.as_raw(),
                )
            });
            result.and(config.close(operation))
        })?;
        // Native CAGRA writes UINT32_MAX and FLT_MAX for exhausted graph slots,
        // including when the requested output index type is Int64. The
        // single_cta and multi_kernel searches clear the top bit of the index.
        for missing in [u32::MAX, u32::MAX >> 1] {
            neighbors
                .inner_mut()
                .replace_int64_value_and_set_paired_float32_infinite(distances.inner_mut(), missing.into(), i64::MAX)
                .map_err(|error| from_cudf(operation, error))?;
        }
        neighbors
            .inner_mut()
            .fill_int64_where_float32_infinite(distances.inner(), i64::MAX)
            .map_err(|error| from_cudf(operation, error))?;
        neighbors.validate_native_index_range_or_sentinel(
            0,
            i64::try_from(self.rows).map_err(|_| invalid_input(operation, "indexed row count exceeds Int64"))?,
            i64::MAX,
            operation,
        )?;
        distances.validate_native_distances_for_valid_neighbors(neighbors, i64::MAX, operation)?;
        Ok(KnnSearchOutput { n_queries, k })
    }

    /// Writes the index to a new file at `path`, with its graph and its dataset.
    ///
    /// `resources` belongs to the caller and may differ from the build
    /// resources. The call waits for the device reads that it issues. The
    /// file format belongs to the loaded cuVS build and carries no checksum;
    /// `deserialize` states what a reader must verify.
    pub fn serialize(&self, resources: &CuvsResources, path: &Path) -> Result<()> {
        let operation = "CagraIndex::serialize";
        if resources.device() != self.resources.device() {
            return Err(invalid_input(operation, "serialization resources and index must use the same CUDA device"));
        }
        let path = native_path(path, operation)?;
        let raw = self.raw.ok_or_else(|| invalid_state(operation, "the CAGRA index has been closed"))?;
        resources.with_native(operation, |native| {
            check_cuvs(operation, || unsafe {
                cuvs_sys::cuvsCagraSerializeGraphAndDataset(native, path.as_ptr(), raw.as_ptr())
            })
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn columns(&self) -> usize {
        self.columns
    }

    /// Reports native destruction errors; failed destruction is retried on drop.
    pub fn close(mut self) -> Result<()> {
        self.close_inner("CagraIndex::close")
    }

    fn close_inner(&mut self, operation: &'static str) -> Result<()> {
        let Some(raw) = self.raw.take() else { return Ok(()) };
        let result = self.resources.with_native(operation, |_| {
            check_cuvs(operation, || unsafe { cuvs_sys::cuvsCagraIndexDestroy(raw.as_ptr()) })
        });
        if result.is_err() {
            self.raw = Some(raw);
        }
        result
    }
}

impl<T: CagraElement> CagraIndex<'static, T> {
    /// Loads an index that [`serialize`](Self::serialize) wrote. The index
    /// allocates on the runtime of `resources`, like one that was built there.
    ///
    /// # Safety
    ///
    /// The file must hold the unmodified bytes that `serialize` wrote with the
    /// same cuVS build for an index of element `T` and of `shape`.
    /// cuVS checks headers but not contents, and a search follows the stored
    /// list and graph entries without bounds checks.
    pub unsafe fn deserialize(resources: &CuvsResources, path: &Path, shape: IndexShape) -> Result<Self> {
        let operation = "CagraIndex::deserialize";
        let path = native_path(path, operation)?;
        let native = resources.with_native(operation, |native| {
            let mut raw = ptr::null_mut();
            check_cuvs(operation, || unsafe { cuvs_sys::cuvsCagraIndexCreate(&mut raw) })?;
            let raw = NonNull::new(raw).ok_or_else(|| invalid_state(operation, "cuVS returned a null CAGRA index"))?;
            let mut dataset = ptr::null_mut();
            let mut columns = 0;
            let mut rows = 0;
            let loaded = check_cuvs(operation, || unsafe {
                cuvs_sys::cuvsCagraDeserializeGraphAndDataset(native, path.as_ptr(), raw.as_ptr(), &mut dataset)
            })
            .and_then(|()| {
                NonNull::new(dataset)
                    .map(DatasetHandle)
                    .ok_or_else(|| invalid_state(operation, "cuVS returned a null CAGRA dataset"))
            })
            .and_then(|dataset| {
                let element = unsafe { (*raw.as_ptr()).dtype };
                if (element.code, element.bits) != (T::DLPACK_CODE, T::DLPACK_BITS) {
                    return Err(invalid_input(operation, "the index file holds another vector element type"));
                }
                check_cuvs(operation, || unsafe { cuvs_sys::cuvsCagraIndexGetSize(raw.as_ptr(), &mut rows) })?;
                check_cuvs(operation, || unsafe { cuvs_sys::cuvsCagraIndexGetDims(raw.as_ptr(), &mut columns) })?;
                let actual =
                    IndexShape { rows: native_count(rows, operation)?, columns: native_count(columns, operation)? };
                shape.require(actual, operation)?;
                Ok(dataset)
            });
            match loaded {
                Ok(dataset) => Ok(NativeCagraIndex { raw, dataset, rows: shape.rows, columns: shape.columns }),
                Err(error) => {
                    unsafe {
                        let _ = cuvs_sys::cuvsCagraIndexDestroy(raw.as_ptr());
                    }
                    Err(error)
                },
            }
        })?;
        Ok(Self::from_native(native, None, resources))
    }

    /// Builds an index that owns its dataset. The preconditions are those of
    /// [`build`](CagraIndex::build). The index stores `dataset` when its row
    /// pitch is a multiple of 16 bytes, and an owning padded copy otherwise.
    pub fn build_owned(resources: &CuvsResources, dataset: OwnedMatrix<T>, params: CagraIndexParams) -> Result<Self> {
        let native = {
            let tensor = dataset.as_validated_tensor(resources)?;
            Self::build_native(resources, &tensor, params, "CagraIndex::build_owned")?
        };
        let storage = row_pitch_is_padded::<T>(native.columns).then_some(dataset);
        Ok(Self::from_native(native, storage, resources))
    }
}

impl<T: CagraElement> Drop for CagraIndex<'_, T> {
    fn drop(&mut self) {
        let _ = self.close_inner("CagraIndex::drop");
    }
}

impl<T: CagraElement> std::fmt::Debug for CagraIndex<'_, T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CagraIndex")
            .field("rows", &self.rows)
            .field("columns", &self.columns)
            .field("dataset", &self.dataset.0)
            .field("owns_dataset_view", &self.storage.is_some())
            .finish_non_exhaustive()
    }
}
