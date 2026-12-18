//! Moving a [`DataFrame`] to pinned host memory and back.
//!
//! A frame moves out buffer by buffer: each column's data buffer, null mask
//! and children are copied as they are into pinned slabs, without allocating
//! device memory, because moving out runs when the query's grant is full.
use std::{
    ptr,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use super::owned::DataFrame;
use crate::{
    core::{
        column::Column,
        error::{self, Error, ErrorCode, Result},
    },
    hash::{FastIndexMap, fast_index_map, fast_index_map_with_capacity},
    runtime::{
        DeviceId,
        execution_domain::ExecutionDomain,
        host_staging::{PinnedSlabLease, PinnedSlabPool},
        quarantine_device_resource,
    },
};

/// Why [`DataFrame::move_to_host`] left a frame on the device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostMoveRefusal {
    /// Another frame, series or export also holds this column.
    SharedColumn {
        /// A name of the shared column in the frame.
        column: String,
    },
    /// The pool's free slabs and the capacity it has left do not cover the
    /// frame.
    PoolFull {
        /// Bytes of the slabs the frame needs.
        slab_bytes: usize,
    },
}

/// The outcome of a [`DataFrame::move_to_host`] that did not move the frame.
#[derive(Debug)]
pub enum HostMoveError {
    /// The frame is returned unchanged, still on the device.
    Refused {
        /// The frame, unchanged.
        frame: Box<DataFrame>,
        /// What prevented the move.
        reason: HostMoveRefusal,
    },
    /// A step before the first copy failed, such as pinning host memory. The
    /// frame is returned unchanged, still on the device.
    Failed {
        /// The frame, unchanged.
        frame: Box<DataFrame>,
        /// The failure.
        error: Error,
    },
    /// A copy was submitted and its completion could not be proven. The
    /// device is quarantined, and the frame's device buffers and its slabs
    /// are leaked for the process lifetime.
    Quarantined(Error),
}

/// A frame whose buffers live in pinned host slabs.
///
/// It keeps the frame's names, several names of one column included, its row
/// count and its execution domain, whose stream and memory resource
/// [`to_device`](Self::to_device) uses. Dropping it returns the slabs to their
/// pool.
pub struct HostDataFrame {
    names: Vec<(String, usize)>,
    nodes: Vec<cudf_sys::cudf_column_host_node_t>,
    num_columns: usize,
    row_count: usize,
    domain: Arc<ExecutionDomain>,
    lease: PinnedSlabLease,
    host_bytes: usize,
    pin_time: Duration,
    copy_time: Duration,
    quarantined: AtomicBool,
}

impl std::fmt::Debug for HostDataFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostDataFrame")
            .field("names", &self.names.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>())
            .field("rows", &self.row_count)
            .field("host_bytes", &self.host_bytes)
            .field("device", &self.domain.device_id())
            .finish()
    }
}

/// The frame's distinct columns, each with how many names refer to it.
struct DistinctColumns<'a> {
    names: Vec<(String, usize)>,
    columns: Vec<(&'a Arc<Column>, usize)>,
}

impl<'a> DistinctColumns<'a> {
    fn of(frame: &'a DataFrame) -> Self {
        let mut index_of: FastIndexMap<*const Column, usize> = fast_index_map();
        let mut names = Vec::with_capacity(frame.columns.len());
        let mut columns: Vec<(&Arc<Column>, usize)> = Vec::with_capacity(frame.columns.len());
        for (name, column) in &frame.columns {
            let index = *index_of.entry(Arc::as_ptr(column)).or_insert_with(|| {
                columns.push((column, 0));
                columns.len() - 1
            });
            columns[index].1 += 1;
            names.push((name.clone(), index));
        }
        Self { names, columns }
    }

    /// A name of the first column that a reference outside this frame also
    /// holds.
    fn first_shared(&self) -> Option<&str> {
        self.columns
            .iter()
            .position(|(column, names)| Arc::strong_count(column) != *names || Arc::weak_count(column) != 0)
            .map(|shared| {
                self.names.iter().find(|(_, index)| *index == shared).expect("each column has a name").0.as_str()
            })
    }

    fn host_bytes(&self) -> Result<usize> {
        self.columns.iter().try_fold(0usize, |total, (column, _)| {
            let bytes = column.device_allocated_size_bytes()?;
            total.checked_add(bytes).ok_or_else(|| {
                Error::new_with(ErrorCode::SizeOverflow, "dataframe::host_layout_bytes", "frame bytes overflow usize")
            })
        })
    }
}

fn host_spans(lease: &PinnedSlabLease) -> Vec<cudf_sys::cudf_host_span_t> {
    lease
        .segments()
        .iter()
        .map(|segment| cudf_sys::cudf_host_span_t { data: segment.ptr.as_ptr().cast(), bytes: segment.bytes })
        .collect()
}

impl DataFrame {
    /// Whether every column of this frame is held by this frame alone, the
    /// precondition of [`move_to_host`](Self::move_to_host). Several names of
    /// one column count as one holder.
    pub fn owns_columns_exclusively(&self) -> bool {
        DistinctColumns::of(self).first_shared().is_none()
    }

    /// Bytes that [`move_to_host`](Self::move_to_host) copies: the sizes of
    /// the distinct columns' device buffers, which the move also frees.
    pub fn host_layout_bytes(&self) -> Result<usize> {
        DistinctColumns::of(self).host_bytes()
    }

    /// Bytes of the slabs of `pool` that [`move_to_host`](Self::move_to_host)
    /// would lease.
    pub fn host_slab_bytes(&self, pool: &PinnedSlabPool) -> Result<usize> {
        Ok(pool.slabs_for(self.host_layout_bytes()?) * pool.slab_bytes())
    }

    /// Moves this frame's buffers into slabs leased from `pool` and releases
    /// its device memory.
    ///
    /// The copies run on the frame's stream, after the work that produced the
    /// frame and after the reads that other streams fenced back into it. The
    /// call may run on any thread. It synchronizes the stream on the host and
    /// only then releases the device buffers. Each buffer is copied as it
    /// is, and no device memory is allocated.
    ///
    /// # Errors
    ///
    /// [`HostMoveError::Refused`] returns the frame when a column is shared
    /// outside it or when the pool cannot cover it, and
    /// [`HostMoveError::Failed`] when a step before the first copy fails.
    /// [`HostMoveError::Quarantined`] reports a copy whose completion could
    /// not be proven.
    pub fn move_to_host(self, pool: &PinnedSlabPool) -> std::result::Result<HostDataFrame, HostMoveError> {
        let operation = "dataframe::move_to_host";
        let distinct = DistinctColumns::of(&self);
        if let Some(column) = distinct.first_shared() {
            let reason = HostMoveRefusal::SharedColumn { column: column.to_string() };
            return Err(HostMoveError::Refused { frame: Box::new(self), reason });
        }
        let host_bytes = match distinct.host_bytes() {
            Ok(bytes) => bytes,
            Err(error) => return Err(HostMoveError::Failed { frame: Box::new(self), error }),
        };
        let mut lease = match pool.try_acquire(pool.slabs_for(host_bytes)) {
            Ok(Some(lease)) => lease,
            Ok(None) => {
                let reason = HostMoveRefusal::PoolFull { slab_bytes: pool.slabs_for(host_bytes) * pool.slab_bytes() };
                return Err(HostMoveError::Refused { frame: Box::new(self), reason });
            },
            Err(error) => return Err(HostMoveError::Failed { frame: Box::new(self), error }),
        };
        let started = Instant::now();
        let handles = distinct.columns.iter().map(|(column, _)| column.raw_handle()).collect::<Vec<_>>();
        let names = distinct.names;
        // SAFETY: `self` is consumed and every distinct column is referenced
        // only by its names in `self`, so no other holder reads the handles
        // while the layout call rebuilds them in place.
        let (nodes, buffers) = match unsafe { describe_host_layout(&handles, host_bytes, operation) } {
            Ok(layout) => layout,
            Err(error) => return Err(HostMoveError::Failed { frame: Box::new(self), error }),
        };

        let spans = host_spans(&lease);
        let mut submitted = 0i32;
        let copied = self.domain.enter_execution().and_then(|exec| {
            error::check_status_in(
                // SAFETY: `buffers` name the live device buffers of the
                // columns `self` holds; the spans are the lease's pinned
                // ranges, which hold `host_bytes`.
                unsafe {
                    cudf_sys::cudf_column_host_layout_copy_to_host_ex(
                        nodes.as_ptr(),
                        buffers.as_ptr(),
                        nodes.len(),
                        spans.as_ptr(),
                        spans.len(),
                        exec.options(),
                        &mut submitted,
                    )
                },
                operation,
            )
        });
        let completed = match copied {
            Err(error) if submitted == 0 => return Err(HostMoveError::Failed { frame: Box::new(self), error }),
            Err(error) => Err(error),
            Ok(()) => self.domain.stream().synchronize().map_err(|error| error.reanchor(operation)),
        };
        if let Err(error) = completed {
            let device = self.domain.device_id();
            quarantine_device_resource(device, "dataframe::move_to_host::device_buffers", &error);
            quarantine_device_resource(device, "dataframe::move_to_host::host_slabs", &error);
            lease.quarantine();
            // The pending copies may still read the device buffers.
            std::mem::forget(self);
            return Err(HostMoveError::Quarantined(error));
        }
        let copy_time = started.elapsed();
        Ok(HostDataFrame {
            names,
            nodes,
            num_columns: handles.len(),
            row_count: self.row_count,
            domain: Arc::clone(&self.domain),
            pin_time: lease.pin_time(),
            lease,
            host_bytes,
            copy_time,
            quarantined: AtomicBool::new(false),
        })
    }
}

/// The host layout of `handles`, whose host bytes must equal `host_bytes`.
///
/// # Safety
///
/// The caller holds the only reference to every handle for the call.
unsafe fn describe_host_layout(
    handles: &[cudf_sys::cudf_column_handle],
    host_bytes: usize,
    operation: &'static str,
) -> Result<(Vec<cudf_sys::cudf_column_host_node_t>, Vec<cudf_sys::cudf_column_device_buffers_t>)> {
    let num_columns = i32::try_from(handles.len())
        .map_err(|_| error::range_limit_error(operation, "column_count", "i32::MAX", handles.len()))?;
    let mut count = 0usize;
    let mut total = 0usize;
    error::check_status_in(
        // SAFETY: a call with no capacity only counts the nodes.
        unsafe {
            cudf_sys::cudf_columns_host_layout(
                handles.as_ptr(),
                num_columns,
                ptr::null_mut(),
                ptr::null_mut(),
                0,
                &mut count,
                &mut total,
            )
        },
        operation,
    )?;
    let empty_node = cudf_sys::cudf_column_host_node_t {
        data_bytes: 0,
        null_mask_bytes: 0,
        type_id: cudf_sys::CUDF_TYPE_EMPTY,
        scale: 0,
        size: 0,
        null_count: 0,
        num_children: 0,
    };
    let mut nodes = vec![empty_node; count];
    let mut buffers = vec![cudf_sys::cudf_column_device_buffers_t { data: ptr::null(), null_mask: ptr::null() }; count];
    error::check_status_in(
        // SAFETY: the arrays hold `count` entries, and the caller's exclusive
        // access lets the call rebuild native columns in place.
        unsafe {
            cudf_sys::cudf_columns_host_layout(
                handles.as_ptr(),
                num_columns,
                nodes.as_mut_ptr(),
                buffers.as_mut_ptr(),
                count,
                &mut count,
                &mut total,
            )
        },
        operation,
    )?;
    if total != host_bytes || count != nodes.len() {
        return Err(Error::new_with(
            ErrorCode::InvariantViolation,
            operation,
            "the host layout of the frame disagrees with its device allocation sizes",
        )
        .with_detail("layout_bytes", total.to_string())
        .with_detail("device_allocated_bytes", host_bytes.to_string()));
    }
    Ok((nodes, buffers))
}

impl HostDataFrame {
    /// Number of names, as in [`DataFrame::num_columns`].
    pub fn num_columns(&self) -> usize {
        self.names.len()
    }

    /// Number of rows of the frame.
    pub fn num_rows(&self) -> usize {
        self.row_count
    }

    /// Column names in frame order.
    pub fn column_names(&self) -> impl Iterator<Item = &str> {
        self.names.iter().map(|(name, _)| name.as_str())
    }

    /// The device the frame came from and returns to.
    pub fn device(&self) -> DeviceId {
        self.domain.device_id()
    }

    /// Bytes of the frame's buffers, which [`to_device`](Self::to_device)
    /// allocates again.
    pub fn host_bytes(&self) -> usize {
        self.host_bytes
    }

    /// Bytes of the slabs this frame holds.
    pub fn slab_bytes(&self) -> usize {
        self.lease.bytes()
    }

    /// Time the move spent pinning new host regions.
    pub fn pin_time(&self) -> Duration {
        self.pin_time
    }

    /// Time the move spent from describing the buffers until its copies
    /// completed, pinning excluded.
    pub fn copy_time(&self) -> Duration {
        self.copy_time
    }

    /// Allocates the frame again through the memory resource of its execution
    /// domain and copies its buffers back on that domain's stream.
    ///
    /// Returns once the copies have completed and the slabs are no longer
    /// read. The host frame is unchanged, so a restore that the query cap
    /// rejects can run again later; every buffer is allocated before the
    /// first copy, so an allocation failure leaves no copy behind and keeps
    /// its query-limit classification.
    ///
    /// # Errors
    ///
    /// An allocation failure, or a failure to submit or complete the copies.
    /// After the latter the device is quarantined, the slabs are never
    /// reused and the restored buffers are leaked.
    pub fn to_device(&self) -> Result<DataFrame> {
        let operation = "host_dataframe::to_device";
        let spans = host_spans(&self.lease);
        let mut handles = vec![ptr::null_mut(); self.num_columns];
        let num_columns = i32::try_from(self.num_columns).expect("the frame was described with an i32 column count");
        let mut submitted = 0i32;
        let exec = self.domain.enter_execution()?;
        let copied = error::check_status_in(
            // SAFETY: the spans are the lease's pinned ranges, which hold the
            // layout's bytes; `handles` has one entry per column.
            unsafe {
                cudf_sys::cudf_columns_from_host_layout_ex(
                    self.nodes.as_ptr(),
                    self.nodes.len(),
                    spans.as_ptr(),
                    spans.len(),
                    exec.options(),
                    handles.as_mut_ptr(),
                    num_columns,
                    &mut submitted,
                )
            },
            operation,
        );
        let completed = match copied {
            Err(error) if submitted == 0 => return Err(error),
            Err(error) => Err(error),
            Ok(()) => self.domain.stream().synchronize().map_err(|error| error.reanchor(operation)),
        };
        if let Err(error) = completed {
            let device = self.domain.device_id();
            quarantine_device_resource(device, "host_dataframe::to_device::device_buffers", &error);
            quarantine_device_resource(device, "host_dataframe::to_device::host_slabs", &error);
            self.quarantined.store(true, Ordering::Release);
            return Err(error);
        }
        let columns = handles
            .into_iter()
            // SAFETY: each handle is an owning column the call returned, with
            // the provenance of this domain.
            .map(|handle| unsafe { Column::from_raw_with_domain(handle, Arc::clone(&self.domain)) }.map(Arc::new))
            .collect::<Result<Vec<_>>>()?;
        let mut named: FastIndexMap<String, Arc<Column>> = fast_index_map_with_capacity(self.names.len());
        for (name, index) in &self.names {
            named.insert(name.clone(), Arc::clone(&columns[*index]));
        }
        Ok(DataFrame::from_raw_parts(named, self.row_count, Arc::clone(&self.domain)))
    }
}

impl Drop for HostDataFrame {
    fn drop(&mut self) {
        if *self.quarantined.get_mut() {
            self.lease.quarantine();
        }
    }
}
