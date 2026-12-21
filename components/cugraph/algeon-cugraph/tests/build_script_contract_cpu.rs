#[expect(dead_code, reason = "shared build helpers also contain functions used only by build.rs")]
#[path = "../build_support.rs"]
mod build_support;

use std::{
    fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use build_support::{
    cuda_compiler, cuda_toolkit_include_dirs, cuda_toolkit_lib_dirs, prioritize_rapids_cccl_include_dirs,
    resolve_shim_compile_layout,
};

fn read_build_rs() -> String {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    fs::read_to_string(manifest_dir.join("build.rs")).expect("failed to read build.rs")
}

struct TestDir {
    path: PathBuf,
}

impl TestDir {
    fn new() -> Self {
        let unique = format!(
            "cugraph-build-test-{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        );
        let path = std::env::temp_dir().join(unique);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
fn rapids_cccl_include_roots_precede_cuda_toolkit_include_roots() {
    let root = TestDir::new();
    let cugraph_include = root.path().join("cugraph").join("include");
    let cuda_include = root.path().join("cuda-13.2").join("targets").join("x86_64-linux").join("include");
    let cuda_cccl_include = cuda_include.join("cccl");
    let rmm_include = root.path().join("rmm").join("include");
    let rapids_libcudacxx = root.path().join("rapids-cccl").join("libcudacxx").join("include");
    let rapids_cub = root.path().join("rapids-cccl").join("cub");
    let rapids_thrust = root.path().join("rapids-cccl").join("thrust");

    for dir in [
        &cugraph_include,
        &cuda_include,
        &cuda_cccl_include,
        &rmm_include,
        &rapids_libcudacxx.join("cuda").join("std"),
        &rapids_cub.join("cub"),
        &rapids_thrust.join("thrust"),
    ] {
        fs::create_dir_all(dir).expect("create include dir");
    }
    fs::write(rapids_libcudacxx.join("cuda").join("std").join("version"), []).expect("version");
    fs::write(rapids_cub.join("cub").join("version.cuh"), []).expect("cub version");
    fs::write(rapids_thrust.join("thrust").join("version.h"), []).expect("thrust version");

    let reordered = prioritize_rapids_cccl_include_dirs(vec![
        cugraph_include.clone(),
        rmm_include.clone(),
        cuda_include.clone(),
        cuda_cccl_include.clone(),
        rapids_thrust.clone(),
        rapids_libcudacxx.clone(),
        rapids_cub.clone(),
    ]);

    assert_eq!(
        reordered,
        vec![
            rapids_thrust,
            rapids_libcudacxx,
            rapids_cub,
            cugraph_include,
            rmm_include,
            cuda_include,
            cuda_cccl_include
        ]
    );
}

#[test]
fn compile_layout_rejects_missing_native_include_dirs() {
    let manifest_dir = Path::new("/tmp/cugraph");

    let err = resolve_shim_compile_layout(manifest_dir, Vec::new()).expect_err("missing native include dirs");

    assert!(err.contains("DEP_CUGRAPH_NATIVE_INCLUDE_DIRS"));
}

#[test]
fn cuda_toolkit_include_roots_cover_toolkit_and_cccl_headers() {
    let root = TestDir::new();
    let include = root.path().join("include");
    let cccl = include.join("cccl");
    fs::create_dir_all(&cccl).expect("create CUDA include dirs");

    assert_eq!(cuda_toolkit_include_dirs(root.path()), vec![include, cccl]);
}

#[test]
fn cuda_toolkit_lib_roots_cover_native_and_per_target_layouts() {
    let root = TestDir::new();
    let lib64 = root.path().join("lib64");
    let target_lib = root.path().join("targets").join("x86_64-linux").join("lib");
    fs::create_dir_all(&lib64).expect("create CUDA lib64");
    fs::create_dir_all(&target_lib).expect("create CUDA per-target lib");

    assert_eq!(cuda_toolkit_lib_dirs(root.path()), vec![lib64, target_lib]);
}

#[test]
fn cuda_compiler_comes_from_the_selected_toolkit_unless_named() {
    let root = TestDir::new();
    assert_eq!(cuda_compiler(None, root.path()), None);

    let nvcc = root.path().join("bin").join("nvcc");
    fs::create_dir_all(nvcc.parent().expect("nvcc directory")).expect("create CUDA bin");
    fs::write(&nvcc, []).expect("nvcc");

    assert_eq!(cuda_compiler(None, root.path()), Some(nvcc.clone().into_os_string()));
    assert_eq!(cuda_compiler(Some("".into()), root.path()), Some(nvcc.into_os_string()));
    assert_eq!(cuda_compiler(Some("/other/nvcc".into()), root.path()), Some("/other/nvcc".into()));
}

#[test]
fn build_rs_gives_requested_link_libraries_a_link_time_search_path() {
    let build_rs = read_build_rs();

    // `-lrmm` and `-lcudart` live outside the cuGraph prefix. An rpath alone
    // sets the loader path but not the linker's search path, so dropping
    // either source makes linking depend on the caller exporting LIBRARY_PATH.
    assert!(
        build_rs.contains("DEP_CUDF_RUST_RMM_RUNTIME_LIB"),
        "build.rs must take the rmm link directory from cudf-sys's published librmm.so"
    );
    assert!(
        build_rs.contains("cuda_toolkit_lib_dirs"),
        "build.rs must add the CUDA toolkit lib directories for -lcudart"
    );

    let link_dirs = build_rs.split("let mut native_link_dirs").nth(1).expect("build.rs must build native_link_dirs");
    let emit = link_dirs.find("for path in &native_link_dirs").expect("build.rs must emit native_link_dirs");
    let collected = &link_dirs[..emit];
    assert!(
        collected.contains("DEP_CUDF_RUST_RMM_RUNTIME_LIB") && collected.contains("cuda_toolkit_lib_dirs"),
        "both sources must reach native_link_dirs before it is emitted as -L search paths"
    );
}
