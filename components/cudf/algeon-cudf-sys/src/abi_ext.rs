//! Rust-only initialization helpers for size-tagged C ABI structs.

#![deny(unsafe_op_in_unsafe_fn)]

use crate::{
    CUDF_MEMORY_FAILURE_DOMAIN_NONE, CUDF_MEMORY_FAILURE_SOURCE_PHYSICAL, CUDF_MEMORY_MANAGER_BASE_CUDA_ASYNC,
    cudf_exec_options_t, cudf_memory_failure_info_t, cudf_memory_manager_installation_identity_t,
    cudf_memory_manager_installation_record_t, cudf_memory_manager_options_t, cudf_memory_pool_usage_t,
    cudf_memory_resource_usage_t, cudf_query_memory_domain_usage_t, cudf_reservation_usage_t,
};

impl cudf_memory_resource_usage_t {
    /// Return a zeroed, size-tagged resource-usage result buffer.
    pub const fn defaults() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>(),
            allocation_limit_bytes: 0,
            current_bytes: 0,
            peak_bytes: 0,
            total_bytes: 0,
            current_aligned_bytes: 0,
            peak_aligned_bytes: 0,
            total_allocations: 0,
            current_allocations: 0,
            peak_allocations: 0,
            failed_allocation_count: 0,
            largest_failed_allocation_bytes: 0,
        }
    }
}

impl Default for cudf_memory_resource_usage_t {
    fn default() -> Self {
        Self::defaults()
    }
}

impl cudf_query_memory_domain_usage_t {
    /// Return a zeroed query-domain usage result buffer.
    pub const fn defaults() -> Self {
        Self {
            resource: cudf_memory_resource_usage_t::defaults(),
            domain_id: 0,
            active_members: 0,
            ceiling_bytes: 0,
            active: 0,
        }
    }
}

impl Default for cudf_query_memory_domain_usage_t {
    fn default() -> Self {
        Self::defaults()
    }
}

impl cudf_reservation_usage_t {
    /// Return a zeroed query-domain member usage result buffer.
    pub const fn defaults() -> Self {
        Self {
            resource: cudf_memory_resource_usage_t::defaults(),
            reservation_id: 0,
            direct_total_allocations: 0,
            routed_total_allocations: 0,
            attached: 0,
        }
    }
}

impl Default for cudf_reservation_usage_t {
    fn default() -> Self {
        Self::defaults()
    }
}

impl cudf_memory_pool_usage_t {
    /// Return a zeroed, size-tagged pool-usage result buffer.
    pub const fn defaults() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>(),
            reserved_current_bytes: 0,
            reserved_high_bytes: 0,
            used_current_bytes: 0,
            used_high_bytes: 0,
        }
    }
}

impl Default for cudf_memory_pool_usage_t {
    fn default() -> Self {
        Self::defaults()
    }
}

impl cudf_memory_failure_info_t {
    /// Return a zeroed, size-tagged allocation-failure payload.
    pub const fn defaults() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>(),
            device_ordinal: -1,
            flags: 0,
            callback_attempt: 0,
            trim_retry_count: 0,
            requested_bytes: 0,
            pool_reserved_current_bytes: 0,
            pool_reserved_high_bytes: 0,
            pool_used_current_bytes: 0,
            pool_used_high_bytes: 0,
            failure_source: CUDF_MEMORY_FAILURE_SOURCE_PHYSICAL,
            domain_kind: CUDF_MEMORY_FAILURE_DOMAIN_NONE,
            domain_primary_id: 0,
            domain_secondary_id: 0,
        }
    }
}

impl Default for cudf_memory_failure_info_t {
    fn default() -> Self {
        Self::defaults()
    }
}

impl cudf_memory_manager_options_t {
    /// Return the ABI-default memory-manager configuration.
    pub const fn defaults() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>(),
            base_kind: CUDF_MEMORY_MANAGER_BASE_CUDA_ASYNC,
            flags: 0,
            initial_pool_size_bytes: 0,
            maximum_pool_size_bytes: 0,
            release_threshold_bytes: u64::MAX,
            allocation_limit_bytes: 0,
        }
    }
}

impl Default for cudf_memory_manager_options_t {
    fn default() -> Self {
        Self::defaults()
    }
}

#[allow(clippy::derivable_impls)]
impl Default for cudf_memory_manager_installation_identity_t {
    fn default() -> Self {
        Self { owner_fingerprint: [0; 16], callback_version: 0, partition_fingerprint: [0; 16] }
    }
}

impl Default for cudf_memory_manager_installation_record_t {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>(),
            device_ordinal: -1,
            flags: 0,
            status: crate::CUDF_MEMORY_MANAGER_INSTALLATION_UNINSTALLED,
            retry: crate::CUDF_MEMORY_MANAGER_INSTALLATION_INSTALLABLE,
            cause: crate::CUDF_MEMORY_MANAGER_INSTALLATION_CAUSE_NONE,
            installation_generation: 0,
            effective_options: cudf_memory_manager_options_t::default(),
            identity: cudf_memory_manager_installation_identity_t::default(),
        }
    }
}

impl cudf_exec_options_t {
    /// Return a zeroed, size-tagged execution-options payload.
    pub const fn defaults() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>(),
            device: -1,
            flags: 0,
            stream: core::ptr::null_mut(),
            mr: core::ptr::null_mut(),
            parquet_pass_read_limit_bytes: 0,
        }
    }
}

impl Default for cudf_exec_options_t {
    fn default() -> Self {
        Self::defaults()
    }
}
