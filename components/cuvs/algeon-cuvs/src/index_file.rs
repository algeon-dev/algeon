//! Paths and handles for the native index files.

use std::{ffi::CString, os::unix::ffi::OsStrExt, path::Path};

use crate::error::{Result, invalid_input};

/// Shape that an index file must have. The native files name no expected
/// shape, so [`deserialize`](crate::IvfFlatIndex::deserialize) callers record
/// it beside the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexShape {
    pub rows: usize,
    pub columns: usize,
}

impl IndexShape {
    pub(crate) fn require(self, actual: Self, operation: &'static str) -> Result<()> {
        if self != actual {
            return Err(invalid_input(operation, "the index file does not have the expected shape")
                .with_context("expected_rows", self.rows)
                .with_context("expected_columns", self.columns)
                .with_context("actual_rows", actual.rows)
                .with_context("actual_columns", actual.columns));
        }
        Ok(())
    }
}

pub(crate) fn native_path(path: &Path, operation: &'static str) -> Result<CString> {
    CString::new(path.as_os_str().as_bytes())
        .map_err(|_| invalid_input(operation, "an index file path must not contain a NUL byte"))
}

/// Converts a row or column count that cuVS reports as a signed integer.
pub(crate) fn native_count(value: i64, operation: &'static str) -> Result<usize> {
    usize::try_from(value).map_err(|_| invalid_input(operation, "cuVS reported a negative index dimension"))
}
