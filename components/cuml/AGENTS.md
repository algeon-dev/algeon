# AGENTS.md

[README.md](README.md) and [algeon-cuml-sys/README.md](algeon-cuml-sys/README.md)
name the crates, the supported algorithms, the upstream pin and native
discovery. The `CumlResources` rustdoc owns the runtime, memory and stream-pool
contracts; [Forks](../../website/docs/reference/forks.md) records the
nvForest patch the native build applies, and
[Building from source](../../website/docs/build/from-source.md#build-cuml)
the native build.

cuML fetches nvForest from its moving `release/<major.minor>` branch. The
configure hook `scripts/build/cmake/nvforest_device_buffer_rmm.cmake` stops
when `scripts/build/patches/nvforest-device-buffer-rmm.patch` no longer
applies; rebase the patch onto the fetched revision instead of dropping the
hook. `scripts/build/build_libcuml.sh` requires `libnvforest.so` to export
RMM's per-device resource map, which only the patched allocation references.

`algeon-cuml-sys/native/src/glm.cu` compiles cuML's private `glm/qn` headers
from the submodule. After a pin change, compare `qn_fit`, its return codes and
the loss classes with what that file uses.

After a change to the shim headers under `algeon-cuml-sys/native`, regenerate
the checked-in bindings with `scripts/dev/bindings.sh cuml`. Generated files
are not edited by hand, and no crate build runs bindgen.
