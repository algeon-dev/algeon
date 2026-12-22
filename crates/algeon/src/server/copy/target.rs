//! The locations `COPY` may write to, and the check that a target is inside
//! one of them.

use std::{
    fmt,
    io::ErrorKind,
    path::{Path, PathBuf},
};

use datafusion::object_store::path::Path as ObjectPath;
use url::Url;

use crate::server::error::{Result, ServerError};

/// One location that `COPY` may write into, from `copy.allowed_targets`: a
/// local directory or an S3 bucket with an optional key prefix. Everything
/// below the location is allowed, by whole path segments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopyTarget(Location);

#[derive(Debug, Clone, PartialEq, Eq)]
enum Location {
    /// Canonical, so a resolved target compares by path components.
    Directory(PathBuf),
    S3 {
        bucket: String,
        prefix: ObjectPath,
    },
}

impl CopyTarget {
    /// Reads one entry: the absolute path of an existing directory, or
    /// `s3://bucket[/prefix]`. Symbolic links in the path are resolved here.
    /// Any other value fails with `invalid_configuration`.
    pub fn parse(entry: &str) -> Result<Self> {
        const FIELD: &str = "copy.allowed_targets";
        match CopyDestination::parse(entry) {
            Ok(CopyDestination::S3 { bucket, key }) => Ok(Self(Location::S3 { bucket, prefix: key })),
            Ok(CopyDestination::File(path)) if entry.starts_with('/') => {
                let directory = path.canonicalize().map_err(|error| {
                    ServerError::invalid_config_with_source(FIELD, format!("`{entry}` cannot be resolved"), error)
                })?;
                if !directory.is_dir() {
                    return Err(ServerError::invalid_config(FIELD, format!("`{entry}` is not a directory")));
                }
                Ok(Self(Location::Directory(directory)))
            },
            _ => Err(ServerError::invalid_config(
                FIELD,
                format!("`{entry}` is neither an absolute directory path nor an s3://bucket/prefix URL"),
            )),
        }
    }

    /// The bucket of an S3 entry.
    pub(in crate::server) fn bucket(&self) -> Option<&str> {
        match &self.0 {
            Location::Directory(_) => None,
            Location::S3 { bucket, .. } => Some(bucket),
        }
    }

    fn contains(&self, destination: &CopyDestination) -> bool {
        match (&self.0, destination) {
            (Location::Directory(directory), CopyDestination::File(file)) => {
                file != directory && file.starts_with(directory)
            },
            (Location::S3 { bucket, prefix }, CopyDestination::S3 { bucket: target_bucket, key }) => {
                bucket == target_bucket && key.prefix_match(prefix).is_some_and(|mut rest| rest.next().is_some())
            },
            _ => false,
        }
    }
}

impl fmt::Display for CopyTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Location::Directory(directory) => directory.display().fmt(f),
            Location::S3 { bucket, prefix } => write!(f, "s3://{bucket}/{prefix}"),
        }
    }
}

/// The one file or object that a `COPY` target names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum CopyDestination {
    File(PathBuf),
    S3 { bucket: String, key: ObjectPath },
}

impl CopyDestination {
    /// Reads `target` with the rules a `LOCATION` is read with: a leading `/`
    /// starts a literal path, and a URL is normalized and percent-decoded
    /// once. A path from this function is not resolved yet.
    pub(super) fn parse(target: &str) -> std::result::Result<Self, &'static str> {
        const FORM: &str = "must be an absolute path, a file:// URL or an s3:// URL";
        if target.starts_with('/') {
            return Ok(Self::File(PathBuf::from(target)));
        }
        let url = Url::parse(target).map_err(|_| FORM)?;
        if url.query().is_some() || url.fragment().is_some() {
            return Err("must not contain a URL query or fragment; percent-encode `?` and `#`");
        }
        match url.scheme() {
            "file" => url.to_file_path().map(Self::File).map_err(|()| FORM),
            "s3" => {
                let bucket = url.host_str().filter(|bucket| !bucket.is_empty()).ok_or("must name a bucket")?;
                if url.port().is_some() || !url.username().is_empty() || url.password().is_some() {
                    return Err("must not contain credentials or a port");
                }
                let key = ObjectPath::from_url_path(url.path()).map_err(|_| "is not a valid object key")?;
                Ok(Self::S3 { bucket: bucket.to_string(), key })
            },
            _ => Err(FORM),
        }
    }

    pub(super) fn file_name(&self) -> Option<&str> {
        match self {
            Self::File(path) => path.file_name().and_then(|name| name.to_str()),
            Self::S3 { key, .. } => key.filename(),
        }
    }

    /// The destination after symbolic links and `..` are resolved, when it is
    /// inside one of `allowed`. Reads the local file system.
    pub(super) fn resolve_within(self, allowed: &[CopyTarget]) -> Option<Self> {
        let resolved = match self {
            Self::File(path) => Self::File(resolve_file(&path)?),
            object @ Self::S3 { .. } => object,
        };
        allowed.iter().any(|target| target.contains(&resolved)).then_some(resolved)
    }
}

/// The canonical path of a file that may not exist, in a directory that may
/// not exist. `None` when the path cannot be resolved. The file itself is not
/// followed when it is a symbolic link, because a write never opens it.
fn resolve_file(path: &Path) -> Option<PathBuf> {
    let name = path.file_name()?;
    let mut existing = path.parent()?;
    let mut missing = vec![name];
    let mut resolved = loop {
        match existing.canonicalize() {
            Ok(directory) if directory.is_dir() => break directory,
            Ok(_) => return None,
            // A dangling link also reports `NotFound`. What it will point to
            // is unknown, so only a name with no entry may be created.
            Err(error) if error.kind() == ErrorKind::NotFound && existing.symlink_metadata().is_err() => {
                // `file_name` is `None` for a trailing `..`, whose meaning
                // depends on a directory that does not exist.
                missing.push(existing.file_name()?);
                existing = existing.parent()?;
            },
            Err(_) => return None,
        }
    };
    resolved.extend(missing.into_iter().rev());
    Some(resolved)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resolves(target: &str, allowed: &str) -> bool {
        let allowed = CopyTarget::parse(allowed).expect("valid entry");
        CopyDestination::parse(target).is_ok_and(|target| target.resolve_within(&[allowed]).is_some())
    }

    #[test]
    fn s3_targets_match_whole_key_segments_of_one_bucket() {
        for allowed in ["s3://bucket/pre", "s3://bucket/pre/"] {
            for inside in [
                "s3://bucket/pre/x.parquet",
                "s3://bucket/pre/a/b/x.parquet",
                "s3://bucket/other/../pre/x.parquet",
                "S3://bucket/pre/x.parquet",
            ] {
                assert!(resolves(inside, allowed), "{inside} in {allowed}");
            }
            for outside in [
                "s3://bucket/prefix2/x.parquet",
                "s3://bucket/pre.parquet",
                "s3://bucket/pre",
                "s3://bucket/pre/../x.parquet",
                "s3://bucket/pre/%2e%2e/x.parquet",
                "s3://bucket/pre%2F..%2Fx.parquet",
                "s3://bucket/PRE/x.parquet",
                "s3://bucket//pre/x.parquet",
                "s3://bucket2/pre/x.parquet",
                "s3://bucket.example/pre/x.parquet",
                "s3://Bucket/pre/x.parquet",
                "s3://bucket:9000/pre/x.parquet",
                "s3://user@bucket/pre/x.parquet",
                "s3://user:secret@bucket/pre/x.parquet",
                "s3://bucket/pre/x.parquet?versionId=1",
                "s3://bucket/pre/x.parquet#part",
                "s3a://bucket/pre/x.parquet",
                "https://bucket/pre/x.parquet",
                "s3:bucket/pre/x.parquet",
                "bucket/pre/x.parquet",
            ] {
                assert!(!resolves(outside, allowed), "{outside} in {allowed}");
            }
        }
        assert!(resolves("s3://bucket/x.parquet", "s3://bucket"), "a bucket without a prefix allows every key");
    }

    #[test]
    fn local_targets_resolve_before_they_are_compared() {
        let root = tempfile::tempdir().unwrap();
        let root = root.path().canonicalize().unwrap();
        let (out, secret) = (root.join("out"), root.join("out-secret"));
        std::fs::create_dir_all(out.join("sub")).unwrap();
        std::fs::create_dir(&secret).unwrap();
        std::os::unix::fs::symlink(&secret, out.join("escape")).unwrap();
        std::os::unix::fs::symlink(root.join("absent"), out.join("dangling")).unwrap();
        std::os::unix::fs::symlink(&out, root.join("alias")).unwrap();
        std::fs::write(out.join("file"), b"").unwrap();
        let (allowed, root) = (out.to_str().unwrap(), root.to_str().unwrap());

        for inside in [
            "/out/x.parquet",
            "/out/sub/x.parquet",
            "/out/new/deeper/x.parquet",
            "/out/sub/../x.parquet",
            "/out//x.parquet",
            "/alias/x.parquet",
        ] {
            assert!(resolves(&format!("{root}{inside}"), allowed), "{inside}");
            assert!(resolves(&format!("file://{root}{inside}"), allowed), "file:// {inside}");
        }
        for outside in [
            "/x.parquet",
            "/out-secret/x.parquet",
            "/out/../x.parquet",
            "/out/../out-secret/x.parquet",
            "/out/escape/x.parquet",
            "/out/dangling/x.parquet",
            "/out/new/../../x.parquet",
            "/out/file/x.parquet",
            "/OUT/x.parquet",
            "/out",
            "/out/..",
        ] {
            assert!(!resolves(&format!("{root}{outside}"), allowed), "{outside}");
        }
        assert!(!resolves(&format!("file://{root}/out/%2e%2e/x.parquet"), allowed), "an encoded `..` is resolved");
        assert!(!resolves(&format!("file://host{root}/out/x.parquet"), allowed), "a URL that names another host");
        assert!(!resolves("out/x.parquet", allowed), "a relative path");
    }
}
