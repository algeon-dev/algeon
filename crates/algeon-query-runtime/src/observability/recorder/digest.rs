//! Keyed source-location identities for retained topology.

use crate::observability::RuntimeSourceLocationId;

pub(super) struct SourceLocationDigestKey(pub(super) [u8; blake3::KEY_LEN]);

impl SourceLocationDigestKey {
    pub(super) fn random() -> Option<Self> {
        let mut key = [0_u8; blake3::KEY_LEN];
        getrandom::fill(&mut key).ok()?;
        Some(Self(key))
    }

    pub(super) fn source_location_id(&self, value: &str) -> RuntimeSourceLocationId {
        let mut hasher = blake3::Hasher::new_keyed(&self.0);
        hasher.update(b"query-engine/runtime-source-location/v2\0");
        hasher.update(value.as_bytes());
        RuntimeSourceLocationId::from_keyed_digest(format!(
            "source_location:blake3_keyed_256:{}",
            hasher.finalize().to_hex()
        ))
    }
}
