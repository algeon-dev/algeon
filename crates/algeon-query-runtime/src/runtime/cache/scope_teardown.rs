//! Teardown proof shared by caches whose entries own an allocation scope.

use cudf::{
    CacheAllocationScope,
    runtime::{DeviceHealthSnapshot, DeviceHealthStatus, device_health_snapshot},
};

/// Why a scope could not be proved empty after its native owner was destroyed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ScopeTeardownFault {
    FenceFailed,
    DeviceQuarantined,
    UsageUnavailable,
    BytesRetained,
}

/// Fences `scope` and checks that no allocation routed through it survived.
///
/// `before` is the device health sampled before the native owner was
/// destroyed. A caller may release the scope's ledger charge only on `Ok`.
pub(super) fn prove_scope_empty(
    scope: &CacheAllocationScope,
    before: &DeviceHealthSnapshot,
) -> std::result::Result<(), ScopeTeardownFault> {
    // Accounting counters alone are not a CUDA completion proof.
    scope.synchronize().map_err(|_error| ScopeTeardownFault::FenceFailed)?;
    let after = device_health_snapshot(scope.device());
    if after.status() != DeviceHealthStatus::Healthy
        || after.quarantined_teardown_count() > before.quarantined_teardown_count()
    {
        return Err(ScopeTeardownFault::DeviceQuarantined);
    }
    let usage = scope.usage().map_err(|_error| ScopeTeardownFault::UsageUnavailable)?;
    if usage.current_bytes != 0 || usage.current_aligned_bytes != 0 || usage.current_allocations != 0 {
        return Err(ScopeTeardownFault::BytesRetained);
    }
    Ok(())
}
