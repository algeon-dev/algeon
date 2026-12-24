use std::{marker::PhantomData, path::Path, ptr, ptr::NonNull};

use crate::{
    brute_force::{DistanceMetric, KnnSearchOutput, matrix_layout, validate_matrix_binding},
    device::{DeviceBuffer, MatrixLayout, ValidatedDeviceTensor},
    dlpack::DlpackTensor,
    elements::IvfElement,
    error::{Result, check_cuvs, from_cudf, invalid_input, invalid_state, require_nonzero},
    index_file::{IndexShape, native_count, native_path},
    params_handle::ParamsHandle,
    resources::CuvsResources,
    row_filter::{NativeRowFilter, RowFilter},
};

#[derive(Debug, Clone, Copy)]
pub struct IvfFlatIndexParams {
    pub metric: DistanceMetric,
    pub n_lists: u32,
    pub kmeans_n_iters: u32,
    pub kmeans_trainset_fraction: f64,
}

impl IvfFlatIndexParams {
    pub fn new(metric: DistanceMetric, n_lists: u32) -> Self {
        Self { metric, n_lists, kmeans_n_iters: 20, kmeans_trainset_fraction: 0.5 }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct IvfFlatSearchParams {
    pub n_probes: u32,
}

impl Default for IvfFlatSearchParams {
    fn default() -> Self {
        Self { n_probes: 20 }
    }
}

/// Owned IVF-Flat index. Native build copies the indexed vectors.
///
/// # Concurrent search
///
/// The index is `Send` and `Sync`. Native search takes `const index&` and one
/// `raft::resources` per call (ivf_flat_search.cuh:415-423, ivf_flat.cpp:70-93).
/// The center norms and accumulated list sizes it reads are written by build
/// and extend only, and the process-wide kernel cache is locked
/// (rtcx/algorithm_planner.hpp:21-24).
pub struct IvfFlatIndex<T: IvfElement> {
    raw: Option<NonNull<cuvs_sys::cuvsIvfFlatIndex>>,
    resources: CuvsResources,
    rows: usize,
    columns: usize,
    n_lists: u32,
    _element: PhantomData<T>,
}

// SAFETY: the native index carries no creator-thread identity. The retained
// build resources are used only to destroy the index, which takes `&mut self`,
// holds the binding extension's execution gate and enters the recorded device.
unsafe impl<T: IvfElement> Send for IvfFlatIndex<T> {}
// SAFETY: shared access reaches native code only through `search_into`, which
// reads the index and uses the caller's resources; see "Concurrent search".
unsafe impl<T: IvfElement> Sync for IvfFlatIndex<T> {}

impl<T: IvfElement> IvfFlatIndex<T> {
    pub fn build(
        resources: &CuvsResources,
        dataset: &ValidatedDeviceTensor<'_, T>,
        params: IvfFlatIndexParams,
    ) -> Result<Self> {
        let operation = "IvfFlatIndex::build";
        validate_matrix_binding(resources, dataset, operation)?;
        if matrix_layout(dataset, operation)? != MatrixLayout::RowMajor {
            return Err(invalid_input(operation, "IVF-Flat dataset must be contiguous row-major"));
        }
        let rows = dataset.rows()?;
        let columns = dataset.columns()?;
        require_nonzero(rows, operation, "dataset rows")?;
        if params.n_lists == 0 || params.n_lists as usize > rows {
            return Err(invalid_input(
                operation,
                format!("n_lists must be between 1 and the number of dataset rows ({rows})"),
            ));
        }
        if params.kmeans_n_iters == 0
            || !params.kmeans_trainset_fraction.is_finite()
            || !(0.0..=1.0).contains(&params.kmeans_trainset_fraction)
            || params.kmeans_trainset_fraction == 0.0
        {
            return Err(invalid_input(
                operation,
                "kmeans_n_iters must be positive and kmeans_trainset_fraction must be in (0, 1]",
            ));
        }
        if params.metric == DistanceMetric::CosineExpanded && columns < 2 {
            return Err(invalid_input(operation, "cosine IVF-Flat requires at least two dimensions"));
        }
        resources.with_native(operation, |native| {
            let mut config = ParamsHandle::new(
                cuvs_sys::cuvsIvfFlatIndexParamsCreate,
                cuvs_sys::cuvsIvfFlatIndexParamsDestroy,
                operation,
                "IVF-Flat params",
            )?;
            unsafe {
                let config_ptr = config.as_ptr();
                (*config_ptr).metric = params.metric.raw();
                (*config_ptr).n_lists = params.n_lists;
                (*config_ptr).kmeans_n_iters = params.kmeans_n_iters;
                (*config_ptr).kmeans_trainset_fraction = params.kmeans_trainset_fraction;
            }
            let mut raw = ptr::null_mut();
            check_cuvs(operation, || unsafe { cuvs_sys::cuvsIvfFlatIndexCreate(&mut raw) })?;
            let raw =
                NonNull::new(raw).ok_or_else(|| invalid_state(operation, "cuVS returned a null IVF-Flat index"))?;
            let mut tensor = DlpackTensor::from_const(dataset.as_tensor());
            let built = check_cuvs(operation, || unsafe {
                cuvs_sys::cuvsIvfFlatBuild(native, config.as_ptr(), tensor.as_mut_ptr(), raw.as_ptr())
            });
            let closed = config.close(operation);
            if let Err(error) = built.and(closed) {
                unsafe {
                    let _ = cuvs_sys::cuvsIvfFlatIndexDestroy(raw.as_ptr());
                }
                return Err(error);
            }
            Ok(Self {
                raw: Some(raw),
                resources: resources.retain(),
                rows,
                columns,
                n_lists: params.n_lists,
                _element: PhantomData,
            })
        })
    }

    /// Search outputs are `[queries.rows(), k]` row-major. Missing neighbors have ordinal `i64::MAX`.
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
        params: IvfFlatSearchParams,
        filter: Option<&RowFilter<'_>>,
        neighbors: &mut DeviceBuffer<i64>,
        distances: &mut DeviceBuffer<f32>,
    ) -> Result<KnnSearchOutput> {
        let operation = "IvfFlatIndex::search_into";
        require_nonzero(k, operation, "k")?;
        if k > self.rows || k > u32::MAX as usize {
            return Err(invalid_input(
                operation,
                format!("k must be at most the number of indexed rows ({}) and fit u32", self.rows),
            ));
        }
        if params.n_probes == 0 || params.n_probes > self.n_lists {
            return Err(invalid_input(operation, "n_probes must be between 1 and n_lists"));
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
                "IVF-Flat queries must be contiguous row-major with the indexed dimension",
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
        let mut filter = NativeRowFilter::new(filter, resources, self.rows, operation)?;
        let raw = self.raw.ok_or_else(|| invalid_state(operation, "the IVF-Flat index has been closed"))?;
        resources.with_native(operation, |native| {
            let mut config = ParamsHandle::new(
                cuvs_sys::cuvsIvfFlatSearchParamsCreate,
                cuvs_sys::cuvsIvfFlatSearchParamsDestroy,
                operation,
                "IVF-Flat search params",
            )?;
            unsafe {
                (*config.as_ptr()).n_probes = params.n_probes;
            }
            let mut query = DlpackTensor::from_const(queries.as_tensor());
            let mut neighbor = DlpackTensor::from_mut(&mut neighbors_view);
            let mut distance = DlpackTensor::from_mut(&mut distances_view);
            let result = check_cuvs(operation, || unsafe {
                cuvs_sys::cuvsIvfFlatSearch(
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
        let indexed_rows =
            i64::try_from(self.rows).map_err(|_| invalid_input(operation, "indexed row count exceeds Int64"))?;
        // cuVS local top-k can return an in-range placeholder ID with an infinite distance.
        neighbors
            .inner_mut()
            .fill_int64_where_float32_infinite(distances.inner(), i64::MAX)
            .map_err(|error| from_cudf(operation, error))?;
        neighbors.validate_native_index_range_or_sentinel(0, indexed_rows, i64::MAX, operation)?;
        distances.validate_native_distances_for_valid_neighbors(neighbors, i64::MAX, operation)?;
        Ok(KnnSearchOutput { n_queries, k })
    }

    /// Writes the index to a new file at `path`, with the vectors in its lists.
    ///
    /// `resources` belongs to the caller and may differ from the build
    /// resources. The call waits for the device reads that it issues. The
    /// file format belongs to the loaded cuVS build and carries no checksum;
    /// `deserialize` states what a reader must verify.
    pub fn serialize(&self, resources: &CuvsResources, path: &Path) -> Result<()> {
        let operation = "IvfFlatIndex::serialize";
        if resources.device() != self.resources.device() {
            return Err(invalid_input(operation, "serialization resources and index must use the same CUDA device"));
        }
        let path = native_path(path, operation)?;
        let raw = self.raw.ok_or_else(|| invalid_state(operation, "the IVF-Flat index has been closed"))?;
        resources.with_native(operation, |native| {
            check_cuvs(operation, || unsafe { cuvs_sys::cuvsIvfFlatSerialize(native, path.as_ptr(), raw.as_ptr()) })
        })
    }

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
        let operation = "IvfFlatIndex::deserialize";
        let path = native_path(path, operation)?;
        resources.with_native(operation, |native| {
            let mut raw = ptr::null_mut();
            check_cuvs(operation, || unsafe { cuvs_sys::cuvsIvfFlatIndexCreate(&mut raw) })?;
            let raw =
                NonNull::new(raw).ok_or_else(|| invalid_state(operation, "cuVS returned a null IVF-Flat index"))?;
            let mut n_lists = 0;
            let mut columns = 0;
            let loaded = check_cuvs(operation, || unsafe {
                cuvs_sys::cuvsIvfFlatDeserialize(native, path.as_ptr(), raw.as_ptr())
            })
            .and_then(|()| {
                let element = unsafe { (*raw.as_ptr()).dtype };
                if (element.code, element.bits) != (T::DLPACK_CODE, T::DLPACK_BITS) {
                    return Err(invalid_input(operation, "the index file holds another vector element type"));
                }
                check_cuvs(operation, || unsafe { cuvs_sys::cuvsIvfFlatIndexGetNLists(raw.as_ptr(), &mut n_lists) })?;
                check_cuvs(operation, || unsafe { cuvs_sys::cuvsIvfFlatIndexGetDim(raw.as_ptr(), &mut columns) })?;
                // The C API has no row count for IVF-Flat.
                shape
                    .require(IndexShape { rows: shape.rows, columns: native_count(columns, operation)? }, operation)?;
                u32::try_from(n_lists).map_err(|_| invalid_input(operation, "the index file has an invalid list count"))
            });
            match loaded {
                Ok(n_lists) => Ok(Self {
                    raw: Some(raw),
                    resources: resources.retain(),
                    rows: shape.rows,
                    columns: shape.columns,
                    n_lists,
                    _element: PhantomData,
                }),
                Err(error) => {
                    unsafe {
                        let _ = cuvs_sys::cuvsIvfFlatIndexDestroy(raw.as_ptr());
                    }
                    Err(error)
                },
            }
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn columns(&self) -> usize {
        self.columns
    }

    /// Report native destruction errors; a failed destruction is retried on drop.
    pub fn close(mut self) -> Result<()> {
        self.close_inner("IvfFlatIndex::close")
    }

    fn close_inner(&mut self, operation: &'static str) -> Result<()> {
        let Some(raw) = self.raw.take() else { return Ok(()) };
        let result = self.resources.with_native(operation, |_| {
            check_cuvs(operation, || unsafe { cuvs_sys::cuvsIvfFlatIndexDestroy(raw.as_ptr()) })
        });
        if result.is_err() {
            self.raw = Some(raw);
        }
        result
    }
}

impl<T: IvfElement> Drop for IvfFlatIndex<T> {
    fn drop(&mut self) {
        let _ = self.close_inner("IvfFlatIndex::drop");
    }
}

impl<T: IvfElement> std::fmt::Debug for IvfFlatIndex<T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("IvfFlatIndex")
            .field("rows", &self.rows)
            .field("columns", &self.columns)
            .finish_non_exhaustive()
    }
}
