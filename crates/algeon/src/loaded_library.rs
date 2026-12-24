//! Identity of the native libraries that this process loaded.

use std::{
    ffi::{CStr, OsStr, c_int, c_void},
    os::unix::ffi::OsStrExt,
    path::Path,
    ptr, slice,
};

/// GNU build ID of the loaded library with the file name `name`, as hex text.
/// The linker derives it from the content of the library, so two builds of one
/// version have different IDs. Returns `None` for a library that is not loaded
/// or was linked without `--build-id`.
pub(crate) fn loaded_library_build_id(name: &str) -> Option<String> {
    let mut search = Search { name, build_id: None };
    // SAFETY: the callback receives `search`, which outlives the call.
    unsafe { libc::dl_iterate_phdr(Some(visit_library), ptr::from_mut(&mut search).cast()) };
    search.build_id
}

struct Search<'a> {
    name: &'a str,
    build_id: Option<String>,
}

/// Reads the build ID of the searched library and stops the iteration there.
unsafe extern "C" fn visit_library(info: *mut libc::dl_phdr_info, _size: usize, data: *mut c_void) -> c_int {
    // SAFETY: the loader passes a valid description, and `data` is the search
    // of the caller above, which nothing else borrows during the iteration.
    let (info, search) = unsafe { (&*info, &mut *data.cast::<Search<'_>>()) };
    if info.dlpi_name.is_null() || info.dlpi_phdr.is_null() {
        return 0;
    }
    // SAFETY: the loader keeps the NUL-terminated name while it iterates.
    let path = unsafe { CStr::from_ptr(info.dlpi_name) };
    if Path::new(OsStr::from_bytes(path.to_bytes())).file_name() != Some(OsStr::new(search.name)) {
        return 0;
    }
    // SAFETY: the loader describes `dlpi_phnum` program headers.
    let headers = unsafe { slice::from_raw_parts(info.dlpi_phdr, usize::from(info.dlpi_phnum)) };
    search.build_id = headers.iter().filter(|header| header.p_type == libc::PT_NOTE).find_map(|header| {
        let address = info.dlpi_addr.wrapping_add(header.p_vaddr) as usize;
        // SAFETY: a note segment of a loaded library is mapped and readable for
        // `p_memsz` bytes, and the loader does not unload it during the iteration.
        let notes =
            unsafe { slice::from_raw_parts(ptr::with_exposed_provenance::<u8>(address), header.p_memsz as usize) };
        gnu_build_id(notes, header.p_align.max(4) as usize)
    });
    1
}

/// Finds the `NT_GNU_BUILD_ID` note in a segment of ELF notes.
fn gnu_build_id(mut notes: &[u8], alignment: usize) -> Option<String> {
    const NT_GNU_BUILD_ID: usize = 3;
    while notes.len() >= 12 {
        let word = |index: usize| {
            let bytes = notes.get(4 * index..4 * index + 4)?.try_into().ok()?;
            usize::try_from(u32::from_ne_bytes(bytes)).ok()
        };
        let (name_bytes, description_bytes, kind) = (word(0)?, word(1)?, word(2)?);
        let description = (12 + name_bytes).next_multiple_of(alignment);
        let next = (description + description_bytes).next_multiple_of(alignment);
        if kind == NT_GNU_BUILD_ID && notes.get(12..12 + name_bytes)? == b"GNU\0" {
            let id = notes.get(description..description + description_bytes)?;
            return Some(id.iter().map(|byte| format!("{byte:02x}")).collect());
        }
        notes = notes.get(next..)?;
    }
    None
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use super::*;

    #[test]
    fn a_loaded_library_is_identified_by_the_build_id_in_its_file() {
        for name in ["libcuvs.so", "libcuvs_c.so"] {
            let build_id = loaded_library_build_id(name).expect("build ID");
            let maps = std::fs::read_to_string("/proc/self/maps").expect("mapped files");
            let path = maps
                .lines()
                .filter_map(|line| line.split_ascii_whitespace().nth(5))
                .find(|path| Path::new(path).file_name() == Some(OsStr::new(name)))
                .expect("loaded library");
            let notes = Command::new("readelf").args(["-n", path]).output().expect("readelf").stdout;
            let notes = String::from_utf8_lossy(&notes);
            assert!(notes.contains(&format!("Build ID: {build_id}")), "{path}: {build_id} {notes}");
        }
        assert_eq!(loaded_library_build_id("libmissing.so"), None);
    }
}
