//! Reports that every device of a backend has permanently closed admission.
//!
//! The device ledgers decide admission health and never reopen. This module
//! only projects their closures into one signal for the backend's owner; the
//! signal outlives the GPU resources, like the backend metrics.

use std::{fmt, sync::Arc};

use query_planning::error::Result;
use tokio::sync::watch;

use crate::runtime::gpu::{DeviceAdmissionHealth, DeviceLedger, LedgerTransitionKind};

/// Permanent admission closure of one device.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct GpuDeviceClosure {
    /// CUDA ordinal of the closed device.
    pub device_ordinal: usize,
    /// Diagnostic text of the fault that first closed the device. Its wording
    /// is not a stable contract.
    pub reason: String,
}

/// Why a backend can no longer run GPU work in this process.
///
/// Every device has closed admission, either for its own fault or because the
/// runtime could not tell which device a fault affected. Admission never
/// reopens; recovery needs a new process. Running out of memory and failed
/// queries do not close admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuBackendFault {
    closures: Vec<GpuDeviceClosure>,
}

impl GpuBackendFault {
    /// One entry per device, in the order the devices closed. The first entry
    /// holds the first fault.
    pub fn closures(&self) -> &[GpuDeviceClosure] {
        &self.closures
    }
}

impl fmt::Display for GpuBackendFault {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("every GPU has permanently closed admission")?;
        for (index, closure) in self.closures.iter().enumerate() {
            let separator = if index == 0 { ": " } else { "; " };
            write!(formatter, "{separator}device {}: {}", closure.device_ordinal, closure.reason)?;
        }
        Ok(())
    }
}

/// Closures seen so far, out of a fixed number of devices.
#[derive(Debug, Clone)]
pub(crate) struct BackendFaultSignal {
    closures: watch::Sender<Vec<GpuDeviceClosure>>,
    device_count: usize,
}

impl BackendFaultSignal {
    pub(crate) fn new(device_count: usize) -> Self {
        Self { closures: watch::Sender::new(Vec::new()), device_count }
    }

    /// Follows the admission closure of `ledger`, including one that happened
    /// before this call.
    pub(crate) fn observe(&self, ledger: &DeviceLedger) -> Result<()> {
        let signal = self.clone();
        ledger.register_admission_observer(Arc::new(move |transition| {
            if transition.kind == LedgerTransitionKind::AdmissionClosed {
                signal.record(transition.snapshot.device_ordinal, &transition.snapshot.health);
            }
        }))?;
        self.record(ledger.device_ordinal(), &ledger.health()?);
        Ok(())
    }

    fn record(&self, device_ordinal: usize, health: &DeviceAdmissionHealth) {
        let DeviceAdmissionHealth::Closed { reason, .. } = health else {
            return;
        };
        self.closures.send_if_modified(|closures| {
            if closures.iter().any(|closure| closure.device_ordinal == device_ordinal) {
                return false;
            }
            closures.push(GpuDeviceClosure { device_ordinal, reason: reason.clone() });
            true
        });
    }

    /// The fault, once every device has closed admission.
    pub(crate) fn fault(&self) -> Option<GpuBackendFault> {
        let closures = self.closures.borrow();
        self.is_complete(&closures).then(|| GpuBackendFault { closures: closures.clone() })
    }

    /// Resolves once every device has closed admission.
    pub(crate) async fn wait(&self) -> GpuBackendFault {
        let mut closures = self.closures.subscribe();
        let closures = closures
            .wait_for(|closures| self.is_complete(closures))
            .await
            .expect("the borrowed signal keeps the channel open");
        GpuBackendFault { closures: closures.clone() }
    }

    fn is_complete(&self, closures: &[GpuDeviceClosure]) -> bool {
        closures.len() == self.device_count
    }
}
