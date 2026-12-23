use std::{marker::PhantomData, path::Path, ptr, ptr::NonNull};

use cudf::TypeId;

use crate::{
    brute_force::{DistanceMetric, KnnSearchOutput, matrix_layout, validate_matrix_binding},
    device::{DeviceBuffer, MatrixLayout, ValidatedDeviceTensor},
    dlpack::DlpackTensor,
    elements::IvfElement,
    error::{Result, check_cuvs, from_cudf, invalid_input, invalid_state, require_nonzero, unsupported},
    index_file::{IndexShape, native_count, native_path},
    params_handle::ParamsHandle,
    resources::CuvsResources,
    row_filter::{NativeRowFilter, RowFilter},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IvfPqCodebookKind {
    PerSubspace,
    PerCluster,
}

#[derive(Debug, Clone, Copy)]
pub struct IvfPqIndexParams {
    pub metric: DistanceMetric,
    pub n_lists: u32,
    pub kmeans_n_iters: u32,
    pub kmeans_trainset_fraction: f64,
    pub pq_dim: u32,
    pub pq_bits: u32,
    pub codebook_kind: IvfPqCodebookKind,
}

impl IvfPqIndexParams {
    pub fn new(metric: DistanceMetric, n_lists: u32) -> Self {
        Self {
            metric,
            n_lists,
            kmeans_n_iters: 20,
            kmeans_trainset_fraction: 0.5,
            pq_dim: 0,
            pq_bits: 8,
            codebook_kind: IvfPqCodebookKind::PerSubspace,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct IvfPqSearchParams {
    pub n_probes: u32,
}

impl Default for IvfPqSearchParams {
    fn default() -> Self {
        Self { n_probes: 20 }
    }
}

/// Owned IVF-PQ index. Native build encodes the indexed vectors.
///
/// # Concurrent search
///
/// The index is `Send` and `Sync`. Native search takes `const index&` and one
/// `raft::resources` per call (ivf_pq_search.cuh:880-888). The index computes
/// its half and int8 centers and rotation matrix on first use without a lock
/// (ivf_pq_index.cu:634-790), and only a search with a half or int8
/// `coarse_search_dtype` reads them (ivf_pq_search.cuh:858-875).
/// [`IvfPqSearchParams`] does not expose that parameter, whose default is
/// float32 (ivf_pq.hpp:208). A search that sets it needs exclusive access.
pub struct IvfPqIndex<T: IvfElement> {
    raw: Option<NonNull<cuvs_sys::cuvsIvfPqIndex>>,
    resources: CuvsResources,
    rows: usize,
    columns: usize,
    n_lists: u32,
    metric: DistanceMetric,
    _element: PhantomData<T>,
}

/// cuVS trains each `2^pq_bits`-entry codebook by balanced k-means, which rejects
/// more centers than training rows (kmeans_balanced_build_clusters_impl.cuh:53).
/// Per-subspace codebooks train on the whole k-means training set; per-cluster
/// codebooks train on one list's rows times `pq_dim` subvectors.
fn validate_codebook_training_rows(
    rows: usize,
    columns: usize,
    params: &IvfPqIndexParams,
    operation: &'static str,
) -> Result<()> {
    let codebook_size = 1_usize << params.pq_bits;
    let training_rows = ivf_pq_training_rows(rows, params.kmeans_trainset_fraction, params.n_lists);
    let available = match params.codebook_kind {
        IvfPqCodebookKind::PerSubspace => training_rows,
        IvfPqCodebookKind::PerCluster => {
            let pq_dim = if params.pq_dim == 0 { automatic_pq_dim(columns) } else { params.pq_dim as usize };
            training_rows.saturating_mul(pq_dim)
        },
    };
    if available < codebook_size {
        return Err(invalid_input(
            operation,
            format!(
                "codebook training has fewer training vectors than the 2^pq_bits entries of a codebook; raise \
                 kmeans_trainset_fraction, lower pq_bits, or index more rows than the current {rows}"
            ),
        ));
    }
    Ok(())
}

/// Mirrors the training-set size of ivf_pq_build.cuh:1277-1280, including its
/// truncating `double` to `size_t` conversion.
fn ivf_pq_training_rows(rows: usize, trainset_fraction: f64, n_lists: u32) -> usize {
    let sampled = ((trainset_fraction * rows as f64) as usize).max(n_lists as usize);
    rows / (rows / sampled).max(1)
}

/// Mirrors `index::calculate_pq_dim` (ivf_pq_index.cu:612-622).
fn automatic_pq_dim(columns: usize) -> usize {
    let dim = if columns >= 128 { columns / 2 } else { columns };
    let multiple_of_32 = dim / 32 * 32;
    if multiple_of_32 > 0 { multiple_of_32 } else { 1 << dim.checked_ilog2().unwrap_or(0) }
}

// SAFETY: the native index carries no creator-thread identity. The retained
// build resources are used only to destroy the index, which takes `&mut self`,
// holds the binding extension's execution gate and enters the recorded device.
unsafe impl<T: IvfElement> Send for IvfPqIndex<T> {}
// SAFETY: shared access reaches native code only through `search_into`, which
// reads the index and uses the caller's resources; see "Concurrent search".
unsafe impl<T: IvfElement> Sync for IvfPqIndex<T> {}

impl<T: IvfElement> IvfPqIndex<T> {
    /// Fails with [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput)
    /// before the native build when a `2^pq_bits`-entry codebook would have
    /// fewer training vectors than entries. Per-subspace codebooks need
    /// `2^pq_bits` k-means training rows; cuVS trains on about
    /// `rows * kmeans_trainset_fraction` rows, and on at least `n_lists`. A
    /// per-cluster build also fails, from the native build, when any
    /// non-empty list has fewer than `2^pq_bits / pq_dim` training rows,
    /// rounded up.
    pub fn build(
        resources: &CuvsResources,
        dataset: &ValidatedDeviceTensor<'_, T>,
        params: IvfPqIndexParams,
    ) -> Result<Self> {
        let operation = "IvfPqIndex::build";
        validate_matrix_binding(resources, dataset, operation)?;
        if matrix_layout(dataset, operation)? != MatrixLayout::RowMajor {
            return Err(invalid_input(operation, "IVF-PQ dataset must be contiguous row-major"));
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
            || !(0.0 < params.kmeans_trainset_fraction && params.kmeans_trainset_fraction <= 1.0)
        {
            return Err(invalid_input(
                operation,
                "kmeans_n_iters must be positive and kmeans_trainset_fraction must be in (0, 1]",
            ));
        }
        if !(4..=8).contains(&params.pq_bits)
            || (params.pq_dim != 0 && !(params.pq_dim as u64 * params.pq_bits as u64).is_multiple_of(8))
        {
            return Err(invalid_input(
                operation,
                "pq_bits must be in 4..=8 and pq_dim * pq_bits must be a multiple of 8",
            ));
        }
        validate_codebook_training_rows(rows, columns, &params, operation)?;
        if params.metric == DistanceMetric::CosineExpanded && columns < 2 {
            return Err(invalid_input(operation, "cosine IVF-PQ requires at least two dimensions"));
        }
        // ivf_pq_search.cuh:657-664 skips integer cosine score rescaling.
        if params.metric == DistanceMetric::CosineExpanded && T::TYPE_ID != TypeId::Float32 {
            return Err(unsupported(
                operation,
                "integer IVF-PQ cosine returns distances on the native integer score scale",
            )
            .with_context("element", format!("{:?}", T::TYPE_ID))
            .with_context("metric", "CosineExpanded"));
        }
        resources.with_native(operation, |native| {
            let mut config = ParamsHandle::new(
                cuvs_sys::cuvsIvfPqIndexParamsCreate,
                cuvs_sys::cuvsIvfPqIndexParamsDestroy,
                operation,
                "IVF-PQ params",
            )?;
            unsafe {
                let config_ptr = config.as_ptr();
                (*config_ptr).metric = params.metric.raw();
                (*config_ptr).n_lists = params.n_lists;
                (*config_ptr).kmeans_n_iters = params.kmeans_n_iters;
                (*config_ptr).kmeans_trainset_fraction = params.kmeans_trainset_fraction;
                (*config_ptr).pq_dim = params.pq_dim;
                (*config_ptr).pq_bits = params.pq_bits;
                (*config_ptr).codebook_kind = match params.codebook_kind {
                    IvfPqCodebookKind::PerSubspace => {
                        cuvs_sys::cuvsIvfPqCodebookGen::CUVS_IVF_PQ_CODEBOOK_GEN_PER_SUBSPACE
                    },
                    IvfPqCodebookKind::PerCluster => {
                        cuvs_sys::cuvsIvfPqCodebookGen::CUVS_IVF_PQ_CODEBOOK_GEN_PER_CLUSTER
                    },
                };
            }
            let mut raw = ptr::null_mut();
            check_cuvs(operation, || unsafe { cuvs_sys::cuvsIvfPqIndexCreate(&mut raw) })?;
            let raw = NonNull::new(raw).ok_or_else(|| invalid_state(operation, "cuVS returned a null IVF-PQ index"))?;
            let mut tensor = DlpackTensor::from_const(dataset.as_tensor());
            let built = check_cuvs(operation, || unsafe {
                cuvs_sys::cuvsIvfPqBuild(native, config.as_ptr(), tensor.as_mut_ptr(), raw.as_ptr())
            });
            let closed = config.close(operation);
            if let Err(error) = built.and(closed) {
                unsafe {
                    let _ = cuvs_sys::cuvsIvfPqIndexDestroy(raw.as_ptr());
                }
                return Err(error);
            }
            Ok(Self {
                raw: Some(raw),
                resources: resources.retain(),
                rows,
                columns,
                n_lists: params.n_lists,
                metric: params.metric,
                _element: PhantomData,
            })
        })
    }

    /// Outputs are `[queries.rows(), k]` row-major. Missing neighbors have ordinal `i64::MAX`.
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
        params: IvfPqSearchParams,
        filter: Option<&RowFilter<'_>>,
        neighbors: &mut DeviceBuffer<i64>,
        distances: &mut DeviceBuffer<f32>,
    ) -> Result<KnnSearchOutput> {
        let operation = "IvfPqIndex::search_into";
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
                "IVF-PQ queries must be contiguous row-major with the indexed dimension",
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
        let raw = self.raw.ok_or_else(|| invalid_state(operation, "the IVF-PQ index has been closed"))?;
        resources.with_native(operation, |native| {
            let mut config = ParamsHandle::new(
                cuvs_sys::cuvsIvfPqSearchParamsCreate,
                cuvs_sys::cuvsIvfPqSearchParamsDestroy,
                operation,
                "IVF-PQ search params",
            )?;
            unsafe {
                (*config.as_ptr()).n_probes = params.n_probes;
            }
            let mut query = DlpackTensor::from_const(queries.as_tensor());
            let mut neighbor = DlpackTensor::from_mut(&mut neighbors_view);
            let mut distance = DlpackTensor::from_mut(&mut distances_view);
            let result = check_cuvs(operation, || unsafe {
                cuvs_sys::cuvsIvfPqSearchWithFilter(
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
        if self.metric == DistanceMetric::CosineExpanded {
            // ivf_pq_search.cuh:657-664 leaves negative cosine scores unconverted; 1 + score is cosine distance.
            distances.inner_mut().add_scalar_to_float32(1.0).map_err(|error| from_cudf(operation, error))?;
        }
        // cuVS may return an in-range placeholder ID with an infinite distance for a missing slot.
        neighbors
            .inner_mut()
            .fill_int64_where_float32_infinite(distances.inner(), i64::MAX)
            .map_err(|error| from_cudf(operation, error))?;
        neighbors.validate_native_index_range_or_sentinel(0, indexed_rows, i64::MAX, operation)?;
        distances.validate_native_distances_for_valid_neighbors(neighbors, i64::MAX, operation)?;
        Ok(KnnSearchOutput { n_queries, k })
    }

    /// Writes the index to a new file at `path`, which holds codes and no
    /// vectors.
    ///
    /// `resources` belongs to the caller and may differ from the build
    /// resources. The call waits for the device reads that it issues. The
    /// file format belongs to the loaded cuVS build and carries no checksum;
    /// `deserialize` states what a reader must verify.
    pub fn serialize(&self, resources: &CuvsResources, path: &Path) -> Result<()> {
        let operation = "IvfPqIndex::serialize";
        if resources.device() != self.resources.device() {
            return Err(invalid_input(operation, "serialization resources and index must use the same CUDA device"));
        }
        let path = native_path(path, operation)?;
        let raw = self.raw.ok_or_else(|| invalid_state(operation, "the IVF-PQ index has been closed"))?;
        resources.with_native(operation, |native| {
            check_cuvs(operation, || unsafe { cuvs_sys::cuvsIvfPqSerialize(native, path.as_ptr(), raw.as_ptr()) })
        })
    }

    /// Loads an index that [`serialize`](Self::serialize) wrote. The index
    /// allocates on the runtime of `resources`, like one that was built there.
    ///
    /// # Safety
    ///
    /// The file must hold the unmodified bytes that `serialize` wrote with the
    /// same cuVS build for an index of element `T` and of `shape`, built with
    /// `metric`.
    /// cuVS checks headers but not contents, and a search follows the stored
    /// list and graph entries without bounds checks.
    pub unsafe fn deserialize(
        resources: &CuvsResources,
        path: &Path,
        shape: IndexShape,
        metric: DistanceMetric,
    ) -> Result<Self> {
        let operation = "IvfPqIndex::deserialize";
        let path = native_path(path, operation)?;
        resources.with_native(operation, |native| {
            let mut raw = ptr::null_mut();
            check_cuvs(operation, || unsafe { cuvs_sys::cuvsIvfPqIndexCreate(&mut raw) })?;
            let raw = NonNull::new(raw).ok_or_else(|| invalid_state(operation, "cuVS returned a null IVF-PQ index"))?;
            let mut n_lists = 0;
            let mut columns = 0;
            let mut rows = 0;
            let loaded = check_cuvs(operation, || unsafe {
                cuvs_sys::cuvsIvfPqDeserialize(native, path.as_ptr(), raw.as_ptr())
            })
            .and_then(|()| {
                check_cuvs(operation, || unsafe { cuvs_sys::cuvsIvfPqIndexGetNLists(raw.as_ptr(), &mut n_lists) })?;
                check_cuvs(operation, || unsafe { cuvs_sys::cuvsIvfPqIndexGetDim(raw.as_ptr(), &mut columns) })?;
                check_cuvs(operation, || unsafe { cuvs_sys::cuvsIvfPqIndexGetSize(raw.as_ptr(), &mut rows) })?;
                let actual =
                    IndexShape { rows: native_count(rows, operation)?, columns: native_count(columns, operation)? };
                shape.require(actual, operation)?;
                u32::try_from(n_lists).map_err(|_| invalid_input(operation, "the index file has an invalid list count"))
            });
            match loaded {
                Ok(n_lists) => Ok(Self {
                    raw: Some(raw),
                    resources: resources.retain(),
                    rows: shape.rows,
                    columns: shape.columns,
                    n_lists,
                    metric,
                    _element: PhantomData,
                }),
                Err(error) => {
                    unsafe {
                        let _ = cuvs_sys::cuvsIvfPqIndexDestroy(raw.as_ptr());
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
        self.close_inner("IvfPqIndex::close")
    }

    fn close_inner(&mut self, operation: &'static str) -> Result<()> {
        let Some(raw) = self.raw.take() else { return Ok(()) };
        let result = self.resources.with_native(operation, |_| {
            check_cuvs(operation, || unsafe { cuvs_sys::cuvsIvfPqIndexDestroy(raw.as_ptr()) })
        });
        if result.is_err() {
            self.raw = Some(raw);
        }
        result
    }
}

impl<T: IvfElement> Drop for IvfPqIndex<T> {
    fn drop(&mut self) {
        let _ = self.close_inner("IvfPqIndex::drop");
    }
}

impl<T: IvfElement> std::fmt::Debug for IvfPqIndex<T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("IvfPqIndex")
            .field("rows", &self.rows)
            .field("columns", &self.columns)
            .finish_non_exhaustive()
    }
}
