//! Parsed forest models kept in host memory between planning passes.

use std::{
    collections::HashMap,
    fmt,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use cuml::ForestModelInfo;
use query_planning::plan::{MlForestModelCacheOutcome, MlForestModelDigest, MlForestModelFormat};

use super::forest_features::UnreadableFeatureNames;
use crate::error::Result;

/// Everything planning derives from the bytes of one model file.
pub(super) struct ParsedForestModel {
    pub(super) digest: MlForestModelDigest,
    pub(super) checkpoint: Arc<[u8]>,
    pub(super) info: ForestModelInfo,
    /// Kept as a result because only a call that binds features by name
    /// reports unreadable names.
    pub(super) feature_names: std::result::Result<Option<Arc<[String]>>, UnreadableFeatureNames>,
}

impl ParsedForestModel {
    /// Host memory the cache is charged for this model.
    fn host_bytes(&self) -> u64 {
        let names = self.feature_names.as_ref().ok().and_then(Option::as_deref).unwrap_or_default();
        let names = names.iter().map(|name| size_of::<String>() + name.len()).sum::<usize>();
        (size_of::<Self>() + self.checkpoint.len() + names) as u64
    }
}

/// Identity and change times of a model file whose content digest is known.
///
/// Two equal stamps mean unchanged content only for a file that
/// [`Self::settled`] accepted before its bytes were read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FileStamp {
    pub(super) device: u64,
    pub(super) inode: u64,
    pub(super) bytes: u64,
    /// Seconds and nanoseconds of the last content change.
    pub(super) modified: (i64, i64),
    /// Seconds and nanoseconds of the last inode change, which no program can
    /// set to a chosen value.
    pub(super) changed: (i64, i64),
}

impl FileStamp {
    /// How long a file must be unchanged before its stamp can stand for its
    /// content. The kernel stamps writes with a clock that ticks every few
    /// milliseconds, so two quick writes can carry equal times. A writer that
    /// maps the file updates the times on its first store after each
    /// writeback, which Linux runs every 30 seconds by default.
    const SETTLED_SECONDS: i64 = 60;

    /// Whether every write after `now`, in seconds since the epoch, gives the
    /// file a different stamp.
    pub(super) fn settled(&self, now: i64) -> bool {
        now.saturating_sub(self.changed.0) >= Self::SETTLED_SECONDS
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ModelKey {
    digest: MlForestModelDigest,
    format: MlForestModelFormat,
}

/// Holds the parsed model once its first caller has parsed it. The lock is
/// held during the parse, so concurrent callers wait for that one result.
type ModelSlot = Arc<Mutex<Option<Arc<ParsedForestModel>>>>;

struct CacheEntry {
    slot: ModelSlot,
    /// Charged bytes; zero while the first caller parses.
    bytes: u64,
    last_used: u64,
    /// Settled stamp of the file last read with this content.
    stamp: Option<FileStamp>,
}

#[derive(Default)]
struct CacheState {
    entries: HashMap<ModelKey, CacheEntry>,
    cached_bytes: u64,
    /// Counts lookups and orders entries by last use.
    clock: u64,
}

impl CacheState {
    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    fn remove(&mut self, key: &ModelKey) {
        if let Some(entry) = self.entries.remove(key) {
            self.cached_bytes -= entry.bytes;
        }
    }

    fn holds(&self, key: &ModelKey, slot: &ModelSlot) -> bool {
        self.entries.get(key).is_some_and(|entry| Arc::ptr_eq(&entry.slot, slot))
    }
}

/// Parsed models by content digest and format.
///
/// The limit bounds the bytes the cache retains and evicts the least recently
/// used models first. A plan that holds an evicted model keeps it alive until
/// the plan is dropped. A model larger than the limit is parsed on every use,
/// which makes a limit of zero turn the cache off. A failed parse is not
/// retained.
pub(super) struct ForestModelCache {
    limit_bytes: u64,
    state: Mutex<CacheState>,
}

impl fmt::Debug for ForestModelCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ForestModelCache").field("limit_bytes", &self.limit_bytes).finish_non_exhaustive()
    }
}

impl ForestModelCache {
    pub(super) fn new(limit_bytes: u64) -> Self {
        Self { limit_bytes, state: Mutex::default() }
    }

    /// The cached model of a file that has not changed since it was read.
    pub(super) fn by_stamp(&self, stamp: &FileStamp, format: MlForestModelFormat) -> Option<Arc<ParsedForestModel>> {
        let mut state = self.state();
        let now = state.tick();
        let (_, entry) = state
            .entries
            .iter_mut()
            .find(|(key, entry)| key.format == format && entry.stamp.as_ref() == Some(stamp))?;
        entry.last_used = now;
        let slot = Arc::clone(&entry.slot);
        // The slot lock is never taken under the state lock, because a parse
        // takes them in the other order.
        drop(state);
        lock(&slot).clone()
    }

    /// The model with the given content, from the cache or from `parse`.
    /// Concurrent calls for one content share a single `parse`.
    pub(super) fn get_or_parse(
        &self,
        digest: MlForestModelDigest,
        format: MlForestModelFormat,
        stamp: Option<FileStamp>,
        parse: impl FnOnce() -> Result<ParsedForestModel>,
    ) -> Result<(Arc<ParsedForestModel>, MlForestModelCacheOutcome)> {
        let key = ModelKey { digest, format };
        let slot = {
            let mut state = self.state();
            let last_used = state.tick();
            let entry = state.entries.entry(key).or_insert_with(|| CacheEntry {
                slot: ModelSlot::default(),
                bytes: 0,
                last_used,
                stamp: None,
            });
            entry.last_used = last_used;
            Arc::clone(&entry.slot)
        };
        let mut parsed = lock(&slot);
        if let Some(model) = parsed.as_ref() {
            if let Some(entry) = self.state().entries.get_mut(&key)
                && stamp.is_some()
            {
                entry.stamp = stamp;
            }
            return Ok((Arc::clone(model), MlForestModelCacheOutcome::Hit));
        }
        match parse() {
            Ok(model) => {
                let model = Arc::new(model);
                *parsed = Some(Arc::clone(&model));
                self.retain(key, &slot, model.host_bytes(), stamp);
                Ok((model, MlForestModelCacheOutcome::Miss))
            },
            Err(error) => {
                let mut state = self.state();
                if state.holds(&key, &slot) {
                    state.remove(&key);
                }
                Err(error)
            },
        }
    }

    /// Charges a freshly parsed model and evicts others until the cache is
    /// within its limit.
    fn retain(&self, key: ModelKey, slot: &ModelSlot, bytes: u64, stamp: Option<FileStamp>) {
        let mut state = self.state();
        if !state.holds(&key, slot) {
            return;
        }
        if bytes > self.limit_bytes {
            state.remove(&key);
            return;
        }
        let entry = state.entries.get_mut(&key).expect("the entry holds this slot");
        entry.bytes = bytes;
        entry.stamp = stamp;
        state.cached_bytes += bytes;
        while state.cached_bytes > self.limit_bytes {
            let oldest = state
                .entries
                .iter()
                .filter(|(other, entry)| **other != key && entry.bytes > 0)
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(other, _)| *other)
                .expect("bytes beyond the newest model belong to other entries");
            state.remove(&oldest);
        }
    }

    fn state(&self) -> MutexGuard<'_, CacheState> {
        lock(&self.state)
    }
}

/// The guarded values stay consistent across a panicking parse, which leaves
/// its slot empty, so a poisoned lock is still usable.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use std::{
        sync::{Arc, Barrier, mpsc},
        thread,
    };

    use cuml::{ForestModelInfo, ForestPrecision};
    use query_planning::plan::{MlForestModelCacheOutcome, MlForestModelDigest, MlForestModelFormat};

    use super::{FileStamp, ForestModelCache, ParsedForestModel};
    use crate::error::{Error, ErrorCode};

    const FORMAT: MlForestModelFormat = MlForestModelFormat::XgboostJson;
    const HIT: MlForestModelCacheOutcome = MlForestModelCacheOutcome::Hit;
    const MISS: MlForestModelCacheOutcome = MlForestModelCacheOutcome::Miss;
    /// Room for two models of [`model`], but not for three.
    const TWO_MODELS: u64 = 2_500;

    fn model(content: &[u8]) -> ParsedForestModel {
        ParsedForestModel {
            digest: MlForestModelDigest::of(content),
            checkpoint: vec![0; 1_000].into(),
            info: ForestModelInfo {
                num_features: 1,
                num_trees: 1,
                native_output_stride: 1,
                precision: ForestPrecision::Single,
            },
            feature_names: Ok(None),
        }
    }

    fn load(cache: &ForestModelCache, content: &[u8], stamp: Option<FileStamp>) -> MlForestModelCacheOutcome {
        let digest = MlForestModelDigest::of(content);
        let (loaded, outcome) = cache.get_or_parse(digest, FORMAT, stamp, || Ok(model(content))).unwrap();
        assert_eq!(loaded.digest, digest);
        outcome
    }

    fn stamp(inode: u64) -> FileStamp {
        FileStamp { device: 1, inode, bytes: 9, modified: (100, 5), changed: (100, 7) }
    }

    #[test]
    fn least_recently_used_models_leave_first_and_the_limit_holds() {
        let cache = ForestModelCache::new(TWO_MODELS);
        assert_eq!((load(&cache, b"a", None), load(&cache, b"b", None)), (MISS, MISS));
        assert_eq!(load(&cache, b"a", None), HIT);
        assert_eq!(load(&cache, b"c", None), MISS, "evicts b");
        assert_eq!((load(&cache, b"a", None), load(&cache, b"c", None)), (HIT, HIT));
        assert_eq!(load(&cache, b"b", None), MISS, "evicts a");
        assert_eq!((load(&cache, b"c", None), load(&cache, b"a", None)), (HIT, MISS));
        assert!(cache.state().cached_bytes <= TWO_MODELS);

        for limit in [0, 1_000] {
            let cache = ForestModelCache::new(limit);
            assert_eq!((load(&cache, b"a", None), load(&cache, b"a", None)), (MISS, MISS), "{limit}");
            assert!(cache.state().entries.is_empty());
        }
    }

    #[test]
    fn a_stamp_finds_only_the_retained_model_it_was_recorded_for() {
        let cache = ForestModelCache::new(TWO_MODELS);
        load(&cache, b"a", Some(stamp(1)));
        let found = cache.by_stamp(&stamp(1), FORMAT).expect("recorded stamp");
        assert_eq!(found.digest, MlForestModelDigest::of(b"a"));
        assert!(cache.by_stamp(&stamp(1), MlForestModelFormat::LightGbm).is_none(), "another format is another parse");
        for changed in [
            FileStamp { device: 2, ..stamp(1) },
            FileStamp { inode: 2, ..stamp(1) },
            FileStamp { bytes: 10, ..stamp(1) },
            FileStamp { modified: (100, 6), ..stamp(1) },
            FileStamp { changed: (100, 8), ..stamp(1) },
        ] {
            assert!(cache.by_stamp(&changed, FORMAT).is_none(), "{changed:?}");
        }
        // The same file now holds other content, and its new stamp is not settled.
        load(&cache, b"b", None);
        assert_eq!(load(&cache, b"b", Some(stamp(2))), HIT);
        assert_eq!(cache.by_stamp(&stamp(2), FORMAT).unwrap().digest, MlForestModelDigest::of(b"b"));
        load(&cache, b"c", None);
        assert!(cache.by_stamp(&stamp(1), FORMAT).is_none(), "an evicted model leaves with its stamp");
    }

    #[test]
    fn a_stamp_settles_once_later_writes_must_change_it() {
        assert!(!stamp(1).settled(100));
        assert!(!stamp(1).settled(159));
        assert!(stamp(1).settled(160));
        assert!(!stamp(1).settled(40), "a clock set back proves nothing");
    }

    #[test]
    fn concurrent_first_uses_share_one_parse() {
        let cache = Arc::new(ForestModelCache::new(TWO_MODELS));
        let (parsing, started) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        let first = {
            let cache = Arc::clone(&cache);
            thread::spawn(move || {
                let digest = MlForestModelDigest::of(b"a");
                let parse = || {
                    parsing.send(()).unwrap();
                    released.recv().unwrap();
                    Ok(model(b"a"))
                };
                cache.get_or_parse(digest, FORMAT, None, parse).unwrap().1
            })
        };
        started.recv().unwrap();
        let ready = Arc::new(Barrier::new(4));
        let others = (0..3)
            .map(|_| {
                let (cache, ready) = (Arc::clone(&cache), Arc::clone(&ready));
                thread::spawn(move || {
                    ready.wait();
                    let digest = MlForestModelDigest::of(b"a");
                    cache.get_or_parse(digest, FORMAT, None, || panic!("the first caller parses")).unwrap().1
                })
            })
            .collect::<Vec<_>>();
        ready.wait();
        // Another model loads while the parse of the first one runs.
        assert_eq!(load(&cache, b"b", None), MISS);
        release.send(()).unwrap();
        assert_eq!(first.join().unwrap(), MISS);
        assert!(others.into_iter().all(|other| other.join().unwrap() == HIT));
    }

    #[test]
    fn a_failed_parse_is_not_retained() {
        let cache = ForestModelCache::new(TWO_MODELS);
        let digest = MlForestModelDigest::of(b"a");
        let failed = || Err(Error::new(ErrorCode::InvalidRequest, "test", "rejected"));
        assert!(cache.get_or_parse(digest, FORMAT, Some(stamp(1)), failed).is_err());
        assert!(cache.state().entries.is_empty());
        assert_eq!((load(&cache, b"a", None), load(&cache, b"a", None)), (MISS, HIT));
    }
}
