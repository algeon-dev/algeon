#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)
tmp_dir=$(mktemp -d "${TMPDIR:-/tmp}/algeon-new-worktree-tests.XXXXXX")
trap 'rm -rf "${tmp_dir}"' EXIT

repo="${tmp_dir}/builds with \$old's paths/algeon"
git init -q "${repo}"
cp "${root}/.gitignore" "${repo}/.gitignore"
git -C "${repo}" add .gitignore
git -C "${repo}" -c core.hooksPath=/dev/null -c commit.gpgsign=false \
    -c user.name='Worktree Test' -c user.email=test@example.invalid commit -qm fixture

# The worktree's base ref may predate the sourceable reset script.
mkdir -p "${repo}/scripts/dev"
cp "${root}/scripts/dev/"{new_worktree,reset_native_environment}.sh "${repo}/scripts/dev/"
bash "${repo}/scripts/dev/new_worktree.sh" isolated HEAD
worktree=$(cd "$(dirname "${repo}")/algeon-wt-isolated" && pwd -P)
git -C "${worktree}" check-ignore -q .envrc.sh

selectors=(
    ALGEON_NATIVE_DIR CUDF_CPP_BUILD_DIR CUDF_INSTALL_DIR INSTALL_PREFIX
    CUVS_CPP_BUILD_DIR CUVS_INSTALL_DIR CUVS_ROOT CUML_CPP_BUILD_DIR CUML_INSTALL_DIR
    CUGRAPH_CMAKE_BUILD_DIR CUGRAPH_INSTALL_DIR CUGRAPH_NATIVE_INCLUDE_DIRS
    CUGRAPH_NATIVE_LINK_DIRS CUGRAPH_RUNTIME_LIB_DIRS CUDF_CMAKE_CUDA_ARCHITECTURES
    LD_LIBRARY_PATH
)
export ALGEON_ROOT=/old/checkout CARGO_TARGET_DIR=/old/checkout/target
export CUDA_HOME=/usr/local/cuda CMAKE_CUDA_ARCHITECTURES=89-real
for selector in "${selectors[@]}"; do
    export "${selector}=/old/checkout/target/native"
done

# shellcheck source=/dev/null
source "${worktree}/.envrc.sh"
[[ "${ALGEON_ROOT}" == "${worktree}" ]]
[[ "${CARGO_TARGET_DIR}" == "${worktree}/target" ]]
[[ "${CUDA_HOME}" == /usr/local/cuda && "${CMAKE_CUDA_ARCHITECTURES}" == 89-real ]]
for selector in "${selectors[@]}"; do
    if [[ -v "${selector}" ]]; then
        printf 'FAIL: generated worktree shell kept %s\n' "${selector}" >&2
        exit 1
    fi
done
echo 'OK: generated worktree shell uses isolated build and loader paths.'
