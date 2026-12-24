//! Runtime-bound safe Rust integration for the scoped cuVS surface used by Algeon.
//!
//! Published as an Algeon implementation dependency. Applications use
//! [`algeon`](https://docs.rs/algeon); workspace code
//! uses this crate for its component contracts. See the
//! [API documentation boundary](https://algeon.dev/design#api-documentation).

mod brute_force;
mod cagra;
mod device;
mod dlpack;
mod elements;
mod error;
mod index_file;
mod ivf_flat;
mod ivf_pq;
mod kmeans;
mod pairwise;
mod params_handle;
mod pca;
mod prepared;
mod resources;
mod row_filter;
mod select_k;

pub use brute_force::{BruteForceIndex, DistanceMetric, KnnSearchOutput};
pub use cagra::{CagraBuildAlgo, CagraIndex, CagraIndexParams, CagraSearchAlgo, CagraSearchParams};
pub use device::{
    DeviceBuffer, DeviceElement, DeviceTensor, DeviceTensorMut, MatrixLayout, OwnedMatrix, ValidatedDeviceTensor,
};
pub use elements::{CagraElement, IvfElement, KMeansElement, PairwiseElement};
pub use error::{Error, ErrorKind, ErrorStatus, Result, allocation_attribution};
pub use index_file::IndexShape;
pub use ivf_flat::{IvfFlatIndex, IvfFlatIndexParams, IvfFlatSearchParams};
pub use ivf_pq::{IvfPqCodebookKind, IvfPqIndex, IvfPqIndexParams, IvfPqSearchParams};
pub use kmeans::{KMeansFit, KMeansInit, KMeansMetric, KMeansModel, KMeansParams, KMeansPrediction};
pub use pairwise::pairwise_distance_into;
pub use pca::{PcaFitTransform, PcaOutputBuffers, PcaParams, PcaSolver, fit_transform_owned};
pub use prepared::{PreparedTensorLease, PreparedValidatedTensorLease};
pub use resources::{CuvsResources, StreamPoolCoverage};
pub use row_filter::{PreparedRowFilterLease, RowFilter};
pub use select_k::select_k_into;
