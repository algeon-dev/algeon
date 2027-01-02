use std::sync::Arc;

use rapids_interop::{
    ActiveLeaseActivation, ActiveLeaseBackend, CompletionAuthority, CompletionWitness, InteropErrorKind,
    LeaseActivation, LeaseBackend, ProducerReadiness, ReadStartAuthority,
};

use super::{
    SHARED_ACTIVATE_LEASE_OP, SHARED_COMPLETE_LEASE_OP, SHARED_DROP_LEASE_OP,
    authorities::producer_readiness_binding,
    sync::{
        complete_same_device_stream_shared, order_consumer_stream_after_producer_readiness_raw,
        synchronize_producer_readiness, synchronize_same_device_stream_raw,
    },
};
#[cfg(any(test, feature = "test-hooks"))]
use crate::runtime::stream_submissions::{self, StreamSubmissionKind};
use crate::{
    interop::map_cudf_error,
    runtime::{self, CudaEvent, DeviceId, execution_domain::ExecutionDomain},
};

struct SharedCudaLeaseActivation {
    _barrier: Option<CudaEvent>,
}

impl ActiveLeaseActivation for SharedCudaLeaseActivation {}

struct SharedCudaLeaseBackend {
    /// The label readers of the exported storage go by. It names the streams
    /// that hold a read lease on that storage.
    exported: Arc<ExecutionDomain>,
}

impl SharedCudaLeaseBackend {
    /// Logs the event that ordering a read by producer stream readiness
    /// records on the producer's stream.
    #[cfg(any(test, feature = "test-hooks"))]
    fn log_producer_record(&self, readiness: ProducerReadiness<'_>) {
        if matches!(readiness, ProducerReadiness::DeviceStreamOrdered { .. }) {
            stream_submissions::record(StreamSubmissionKind::EventRecord, self.exported.stream());
        }
    }
}

// SAFETY: activation installs readiness waits on the consumer stream, unless
// that stream already waited for the exported storage to get a read lease, and
// the lease keeps the storage until the consumer's reads complete. Complete
// records a fence after its reads; fallback synchronizes that stream directly.
unsafe impl ActiveLeaseBackend for SharedCudaLeaseBackend {
    fn activate(
        &self,
        readiness: ProducerReadiness<'_>,
        read_start: ReadStartAuthority<'_>,
        _completion: CompletionAuthority<'_>,
    ) -> rapids_interop::Result<LeaseActivation> {
        let producer_readiness = producer_readiness_binding(readiness, SHARED_ACTIVATE_LEASE_OP)?;

        match read_start {
            ReadStartAuthority::SynchronousByReturn => {
                // A host wait: nothing is submitted to the producer's stream.
                synchronize_producer_readiness(producer_readiness, SHARED_ACTIVATE_LEASE_OP)?;
                Ok(LeaseActivation::noop())
            },
            ReadStartAuthority::ConsumerStream { stream } => {
                let consumer_device = DeviceId::new(stream.device() as usize).map_err(|error| {
                    map_cudf_error(InteropErrorKind::ReadinessUnavailable, SHARED_ACTIVATE_LEASE_OP, error)
                })?;
                // A record here would submit to the producer's stream from
                // the consumer's thread.
                if matches!(readiness, ProducerReadiness::DeviceStreamOrdered { .. })
                    && self.exported.read_is_leased_to_cuda_stream(consumer_device, stream.as_raw())
                {
                    #[cfg(any(test, feature = "test-hooks"))]
                    stream_submissions::record_leased_read();
                    return Ok(LeaseActivation::noop());
                }
                let crosses_streams = matches!(
                    readiness,
                    ProducerReadiness::DeviceStreamOrdered { stream: producer } if producer.as_raw() != stream.as_raw()
                );
                // Published storage is read from other threads, so a reader
                // without a lease waits on the host for its stream and
                // submits nothing to it.
                if crosses_streams && self.exported.is_published() {
                    synchronize_producer_readiness(producer_readiness, SHARED_ACTIVATE_LEASE_OP)?;
                    return Ok(LeaseActivation::noop());
                }
                // Unpublished storage of another stream: the event recorded
                // below is a submission to that stream, so this thread enters
                // it as one submitter, like any caller that does not hold the
                // stream's lease.
                let _submission = match readiness {
                    ProducerReadiness::DeviceStreamOrdered { stream: producer }
                        if producer.as_raw() != stream.as_raw() =>
                    {
                        Some(self.exported.stream().enter_submission())
                    },
                    ProducerReadiness::DeviceStreamOrdered { .. } | ProducerReadiness::DeviceEventOrdered { .. } => {
                        None
                    },
                };
                let barrier = order_consumer_stream_after_producer_readiness_raw(
                    producer_readiness,
                    stream.as_raw(),
                    consumer_device,
                    SHARED_ACTIVATE_LEASE_OP,
                )?;
                #[cfg(any(test, feature = "test-hooks"))]
                if barrier.is_some() {
                    self.log_producer_record(readiness);
                }

                Ok(match barrier {
                    Some(barrier) => {
                        LeaseActivation::with_state(Arc::new(SharedCudaLeaseActivation { _barrier: Some(barrier) }))
                    },
                    None => LeaseActivation::noop(),
                })
            },
        }
    }

    fn complete(
        &self,
        readiness: ProducerReadiness<'_>,
        completion: CompletionAuthority<'_>,
    ) -> rapids_interop::Result<Option<CompletionWitness>> {
        match completion {
            CompletionAuthority::SynchronousByReturn => Ok(None),
            CompletionAuthority::SameDeviceStream { stream } => {
                let producer_device = DeviceId::new(readiness.device() as usize).map_err(|error| {
                    map_cudf_error(InteropErrorKind::ReadinessUnavailable, SHARED_COMPLETE_LEASE_OP, error)
                })?;
                let consumer_device = DeviceId::new(stream.device() as usize).map_err(|error| {
                    map_cudf_error(InteropErrorKind::ReadinessUnavailable, SHARED_COMPLETE_LEASE_OP, error)
                })?;
                complete_same_device_stream_shared(
                    producer_device,
                    stream.as_raw(),
                    consumer_device,
                    SHARED_COMPLETE_LEASE_OP,
                )
                .map(Some)
            },
        }
    }

    fn drop_incomplete(
        &self,
        _readiness: ProducerReadiness<'_>,
        completion: CompletionAuthority<'_>,
    ) -> rapids_interop::Result<()> {
        match completion {
            CompletionAuthority::SynchronousByReturn => Ok(()),
            CompletionAuthority::SameDeviceStream { stream } => {
                let device = DeviceId::new(stream.device() as usize).map_err(|error| {
                    map_cudf_error(InteropErrorKind::ReadinessUnavailable, SHARED_DROP_LEASE_OP, error)
                })?;
                synchronize_same_device_stream_raw(stream.as_raw(), device, SHARED_DROP_LEASE_OP).map_err(|error| {
                    runtime::quarantine_device_resource(device, SHARED_DROP_LEASE_OP, &error);
                    map_cudf_error(InteropErrorKind::ReadinessUnavailable, SHARED_DROP_LEASE_OP, error)
                })
            },
        }
    }
}

/// The lease backend of an export whose storage is labelled `exported`.
pub(crate) fn shared_cuda_lease_backend(exported: &Arc<ExecutionDomain>) -> LeaseBackend {
    LeaseBackend::new(SharedCudaLeaseBackend { exported: Arc::clone(exported) })
}
