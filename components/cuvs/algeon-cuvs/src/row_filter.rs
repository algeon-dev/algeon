use std::marker::PhantomData;

use cudf::interop::contract::{
    ActiveColumnReadLease, CompletionAuthority, LeaseCompletion, PhysicalValidity, PreparedColumnExport,
    ReadStartAuthority,
};

use crate::{
    device::{DeviceElement, DeviceTensor},
    dlpack::DlpackTensor,
    error::{Result, from_interop, invalid_input},
    prepared::{require_binding_device, require_device_export},
    resources::CuvsResources,
};

/// The rows of an index that a search may return, as a cuVS bitset.
///
/// Bit `i` belongs to the row that the index build read at position `i`. A set
/// bit keeps the row. The bits are the validity mask of a column with one row
/// per indexed row, so a null row of that column is never a neighbor.
///
/// The filter borrows the mask. cuVS reads it on the stream of the resources
/// that activated it and keeps no reference after the search has been
/// enqueued.
pub struct RowFilter<'a> {
    words: DeviceTensor<'a, u32>,
    rows: usize,
}

impl RowFilter<'_> {
    /// Number of rows the filter covers, which is the row count of the index.
    pub fn rows(&self) -> usize {
        self.rows
    }

    fn validate(&self, resources: &CuvsResources, indexed_rows: usize, operation: &'static str) -> Result<()> {
        if self.words.binding_id() != resources.binding_id() {
            return Err(invalid_input(
                operation,
                "row filter and cuVS resources must use the same exact runtime binding",
            )
            .with_context("filter_binding_id", self.words.binding_id())
            .with_context("resource_binding_id", resources.binding_id()));
        }
        if self.rows != indexed_rows {
            return Err(invalid_input(operation, "a row filter must cover every indexed row")
                .with_context("filter_rows", self.rows)
                .with_context("indexed_rows", indexed_rows));
        }
        Ok(())
    }
}

impl std::fmt::Debug for RowFilter<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("RowFilter").field("rows", &self.rows).finish_non_exhaustive()
    }
}

/// The native argument for an optional [`RowFilter`], alive for one search call.
pub(crate) struct NativeRowFilter<'a>(Option<DlpackTensor<'a>>);

impl<'a> NativeRowFilter<'a> {
    pub(crate) fn new(
        filter: Option<&'a RowFilter<'_>>,
        resources: &CuvsResources,
        indexed_rows: usize,
        operation: &'static str,
    ) -> Result<Self> {
        filter
            .map(|filter| {
                filter.validate(resources, indexed_rows, operation)?;
                Ok(DlpackTensor::from_const(&filter.words))
            })
            .transpose()
            .map(Self)
    }

    /// The returned address stays valid while `self` is borrowed by the call.
    pub(crate) fn as_raw(&mut self) -> cuvs_sys::cuvsFilter {
        match &mut self.0 {
            Some(words) => cuvs_sys::cuvsFilter {
                addr: words.as_mut_ptr().expose_provenance(),
                type_: cuvs_sys::cuvsFilterType::BITSET,
            },
            None => cuvs_sys::cuvsFilter { addr: 0, type_: cuvs_sys::cuvsFilterType::NO_FILTER },
        }
    }
}

/// An activated read of a column's validity mask with the filter it backs.
#[must_use = "row filter reads must be completed explicitly after the search has been enqueued"]
pub struct PreparedRowFilterLease<'export, 'producer, 'consumer> {
    filter: RowFilter<'export>,
    lease: Option<ActiveColumnReadLease<'export, 'producer, 'consumer>>,
    _consumer: PhantomData<&'consumer CuvsResources>,
}

impl<'export> PreparedRowFilterLease<'export, '_, '_> {
    pub fn filter(&self) -> &RowFilter<'export> {
        &self.filter
    }

    /// Complete producer lifetime protection after every search that reads
    /// the filter has been enqueued onto the runtime stream.
    pub fn complete(mut self) -> Result<LeaseCompletion> {
        let operation = "PreparedRowFilterLease::complete";
        let lease =
            self.lease.take().ok_or_else(|| invalid_input(operation, "row filter lease was already completed"))?;
        lease.complete().map_err(|error| from_interop(operation, error))
    }
}

impl std::fmt::Debug for PreparedRowFilterLease<'_, '_, '_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PreparedRowFilterLease")
            .field("filter", &self.filter)
            .field("completed", &self.lease.is_none())
            .finish_non_exhaustive()
    }
}

impl CuvsResources {
    /// Activates the validity mask of a prepared column as a [`RowFilter`].
    ///
    /// The export needs a validity mask, a zero offset and a retained storage
    /// owner. The active lease keeps that owner, so the mask outlives queued
    /// searches even when the lease is forgotten.
    pub fn activate_row_filter<'export, 'producer, 'consumer>(
        &'consumer self,
        export: &'export PreparedColumnExport<'producer>,
    ) -> Result<PreparedRowFilterLease<'export, 'producer, 'consumer>> {
        let operation = "CuvsResources::activate_row_filter";
        self.validate_exact_binding(operation)?;
        require_device_export(export, operation)?;
        if export.retained_owner().is_none() {
            return Err(invalid_input(operation, "a row filter column must retain its storage owner"));
        }
        let column = export.column();
        let PhysicalValidity::ValidityMask { mask, .. } = column.validity() else {
            return Err(invalid_input(operation, "a row filter column must carry a validity mask"));
        };
        if column.offset() != 0 {
            return Err(invalid_input(operation, "a row filter column must start at bit zero of its validity mask"));
        }
        let binding = export
            .bindings()
            .iter()
            .find(|binding| binding.id() == *mask)
            .ok_or_else(|| invalid_input(operation, "row filter validity binding is missing"))?;
        let binding_device = require_binding_device(binding, self.device().ordinal() as i32, operation)?;
        let runtime_binding = self.runtime().execution_binding().map_err(|error| from_interop(operation, error))?;
        let stream = runtime_binding.cuda_stream();
        let lease = export
            .try_activate_read_lease(
                ReadStartAuthority::ConsumerStream { stream },
                CompletionAuthority::SameDeviceStream { stream },
            )
            .map_err(|error| from_interop(operation, error))?;
        // The export counts the bytes that hold the rows. libcudf reads masks as
        // 32-bit words, so every mask that it accepts backs its last word.
        let words = column.len().div_ceil(u32::DLPACK_BITS.into());
        let words = DeviceTensor::from_parts(
            binding.bytes().base_ptr() as *mut std::ffi::c_void,
            binding_device,
            &[words],
            None,
            words * size_of::<u32>(),
            0,
            self.binding_id(),
            operation,
        )?;
        Ok(PreparedRowFilterLease {
            filter: RowFilter { words, rows: column.len() },
            lease: Some(lease),
            _consumer: PhantomData,
        })
    }
}
