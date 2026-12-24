# Repository configuration

This is the repository's only configuration directory.

- `nextest.toml` defines the [test lanes](../scripts/test-harness.md#harness-internals).
  CPU tests opt in by target suffix, binary, module or case. Exclusive
  targets, `gpu_exclusive` modules and listed hardware tests run alone and
  last. Other tests run in the `gpu` group. The `[scripts.wrapper.gpu-lock]`
  entry runs every test through `scripts/ci/nextest_gpu_lock.sh`, which takes
  `/tmp/cudf-gpu.lock` shared for `gpu` and exclusive for `gpu-exclusive`.
- `policies/` contains repository-owned validation and CPU packaging policy
  data.
- Component crates consume this root policy; no component-local workspace,
  lockfile, lane catalog, or configuration directory is authoritative.

Executable implementations belong under `scripts/`, not in this directory.
