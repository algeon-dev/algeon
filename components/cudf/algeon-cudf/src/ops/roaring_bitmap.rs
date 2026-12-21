//! Device-resident 64-bit roaring bitmaps and the row keep masks built from
//! them.
//!
//! [`Runtime::roaring_bitmap64`] copies a [`RoaringTreemap`] to the device,
//! and [`Runtime::roaring_keep_mask`] turns bitmaps of deleted row positions
//! into a `Bool8` mask for [`crate::FrameOps::filter`].
//!
//! # Example
//!
//! ```no_run
//! use cudf::{RowMaskSegment, Runtime};
//! use roaring::RoaringTreemap;
//!
//! let rt = Runtime::new().unwrap();
//! let deleted: RoaringTreemap = [1u64, 3].into_iter().collect();
//! let bitmap = rt.roaring_bitmap64(&deleted).unwrap();
//! let mask = rt
//!     .roaring_keep_mask(&[RowMaskSegment {
//!         bitmap: Some(&bitmap),
//!         first_row: 0,
//!         row_count: 4,
//!     }])
//!     .unwrap();
//! assert_eq!(
//!     mask.to_vec_strict::<bool>().unwrap(),
//!     vec![true, false, true, false]
//! );
//! ```

use std::{
    fmt,
    ptr::{self, NonNull},
    sync::Arc,
};

use roaring::RoaringTreemap;

use crate::{
    core::{
        column::Column,
        error::{self, Error, ErrorCode, Result},
        native_teardown::drop_device_owned_handle,
    },
    frame::series::Series,
    runtime::{Runtime, execution_domain::ExecutionDomain, execution_resolver::ResolvedExecution},
};

struct RoaringBitmap64Handle {
    handle: NonNull<cudf_sys::cudf_roaring_bitmap64_handle_state>,
    domain: Arc<ExecutionDomain>,
}

// SAFETY: the native bitmap is immutable after construction: libcudf
// materializes it before the create call returns, and membership queries only
// read the device storage. The handle borrows no host or device memory, so it
// may be used and destroyed from any thread; destroy enters the creation
// device itself.
unsafe impl Send for RoaringBitmap64Handle {}
unsafe impl Sync for RoaringBitmap64Handle {}

impl Drop for RoaringBitmap64Handle {
    fn drop(&mut self) {
        drop_device_owned_handle(
            self.handle.as_ptr(),
            self.domain.device_id(),
            "RoaringBitmap64::drop",
            |owned| unsafe { cudf_sys::cudf_roaring_bitmap64_destroy(owned) },
        );
    }
}

/// A 64-bit roaring bitmap held in device memory.
///
/// Built by [`Runtime::roaring_bitmap64`] and read by
/// [`Runtime::roaring_keep_mask`]. The bitmap is immutable, so one value can
/// be shared across threads and used by several keep-mask calls at once.
///
/// Its device memory was allocated on the creating runtime's stream through
/// the device memory domain: a [`crate::QueryMemoryDomain`] member attached to
/// that stream is charged, and otherwise the runtime's memory resource holds
/// the bytes. Dropping the bitmap releases them on that stream, after work
/// already ordered there, including keep masks enqueued on other streams.
pub struct RoaringBitmap64 {
    handle: RoaringBitmap64Handle,
    device_bytes: usize,
    len: u64,
}

impl RoaringBitmap64 {
    /// Bytes of the serialized bitmap held on the device, equal to
    /// [`RoaringTreemap::serialized_size`] of the source.
    ///
    /// libcudf also allocates a bucket directory with one small descriptor
    /// per distinct upper 32 bits of the keys; those bytes are not included.
    pub fn device_bytes(&self) -> usize {
        self.device_bytes
    }

    /// Number of keys in the bitmap.
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Whether the bitmap holds no keys.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl fmt::Debug for RoaringBitmap64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RoaringBitmap64")
            .field("handle", &self.handle.handle)
            .field("device_bytes", &self.device_bytes)
            .field("len", &self.len)
            .finish()
    }
}

/// One run of consecutive row positions for [`Runtime::roaring_keep_mask`].
///
/// Row `i` of the segment, for `i` in `0..row_count`, has position
/// `first_row + i`. A segment with no bitmap keeps all of its rows.
#[derive(Debug, Clone, Copy)]
pub struct RowMaskSegment<'a> {
    /// Positions to drop, or `None` to keep every row.
    pub bitmap: Option<&'a RoaringBitmap64>,
    /// Position of the segment's first row.
    pub first_row: u64,
    /// Number of rows in the segment.
    pub row_count: u64,
}

impl Runtime {
    /// Copy `bitmap` to this runtime's device.
    ///
    /// The bitmap is serialized in the portable 64-bit roaring format and
    /// copied on this runtime's stream; the call blocks until the copy has
    /// completed. Device memory is charged as described on
    /// [`RoaringBitmap64`], so run under a query execution's [`crate::Exec`]
    /// (`runtime.on(exec)?`) to count it against that query.
    pub fn roaring_bitmap64(&self, bitmap: &RoaringTreemap) -> Result<RoaringBitmap64> {
        let operation = "runtime::roaring_bitmap64";
        let mut bytes = Vec::with_capacity(bitmap.serialized_size());
        bitmap.serialize_into(&mut bytes).map_err(|io_error| {
            Error::new_with(
                ErrorCode::InvariantViolation,
                operation,
                format!("serializing a roaring treemap into memory failed: {io_error}"),
            )
        })?;

        let mut raw = ptr::null_mut();
        {
            let execution = self.execution_domain().enter_execution()?;
            error::check_status_in_with_details(
                unsafe {
                    cudf_sys::cudf_roaring_bitmap64_create_ex(
                        bytes.as_ptr(),
                        bytes.len(),
                        &mut raw,
                        execution.options(),
                    )
                },
                operation,
                [("serialized_bytes", bytes.len().to_string())],
            )?;
        }
        let handle = RoaringBitmap64Handle {
            handle: error::require_non_null(raw, operation, "roaring bitmap")?,
            domain: Arc::clone(self.execution_domain()),
        };

        let mut device_bytes = 0usize;
        error::check_status_in(
            unsafe { cudf_sys::cudf_roaring_bitmap64_device_allocated_size(handle.handle.as_ptr(), &mut device_bytes) },
            operation,
        )?;
        let mut len = 0u64;
        error::check_status_in(
            unsafe { cudf_sys::cudf_roaring_bitmap64_cardinality(handle.handle.as_ptr(), &mut len) },
            operation,
        )?;
        Ok(RoaringBitmap64 { handle, device_bytes, len })
    }

    /// Build a non-null `Bool8` keep mask over `segments`, in this runtime.
    ///
    /// The mask has the sum of the segments' `row_count` rows, in segment
    /// order. Row `i` of a segment is `true` unless the segment's bitmap
    /// contains `first_row + i`. Pass it to [`crate::FrameOps::filter`] to
    /// drop the listed positions.
    ///
    /// The mask is allocated from this runtime's memory resource. Each
    /// segment with a bitmap also allocates temporary `UInt64` keys, 8 bytes
    /// per row, through the device memory domain on this runtime's stream, and
    /// releases them before the next segment, so the transient device memory
    /// is 8 bytes per row of the largest such segment plus the mask. The call
    /// enqueues the work without waiting for it. A bitmap created on another
    /// stream of the same device is ordered against this stream in both
    /// directions.
    ///
    /// A total above `i32::MAX` rows, or a segment whose last position
    /// exceeds `u64::MAX`, fails with [`ErrorCode::SizeOverflow`] before any
    /// allocation. A bitmap on another device fails with
    /// [`ErrorCode::CrossDeviceInputs`].
    pub fn roaring_keep_mask(&self, segments: &[RowMaskSegment<'_>]) -> Result<Series> {
        let operation = "runtime::roaring_keep_mask";
        let execution = ResolvedExecution::with_output_domain(
            Arc::clone(self.execution_domain()),
            segments.iter().filter_map(|segment| segment.bitmap.map(|bitmap| &bitmap.handle.domain)),
            operation,
        )?;
        let raw_segments: Vec<cudf_sys::cudf_roaring_bitmap64_row_segment_t> = segments
            .iter()
            .map(|segment| cudf_sys::cudf_roaring_bitmap64_row_segment_t {
                bitmap: segment.bitmap.map_or(ptr::null_mut(), |bitmap| bitmap.handle.handle.as_ptr()),
                first_row: segment.first_row,
                row_count: segment.row_count,
            })
            .collect();

        let mut out = ptr::null_mut();
        error::check_status_in_with_details(
            unsafe {
                cudf_sys::cudf_roaring_bitmap64_keep_mask_ex(
                    raw_segments.as_ptr(),
                    raw_segments.len(),
                    &mut out,
                    execution.exec_options(),
                )
            },
            operation,
            [("segments", raw_segments.len().to_string())],
        )?;
        let column = unsafe { Column::from_raw_with_domain(out, Arc::clone(execution.output_domain())) }?;
        Series::from_column(column)
    }
}
