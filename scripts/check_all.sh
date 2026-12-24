#!/usr/bin/env bash
# The one validation entry. With no arguments it runs the full pre-merge gate;
# --fast is a partial edit loop, and --native-free is the partial subset that
# needs no GPU or native RAPIDS build (GitHub Actions runs it). Test selection,
# GPU locking, and timeouts live in .config/nextest.toml; this script runs
# everything else around the tests.
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "${ROOT}" || exit 2

# Keep build-script fingerprints and doctest loading identical across phases.
export LD_LIBRARY_PATH="${ROOT}/target/native/cudf-install/lib:${ROOT}/target/native/cuvs-install/lib:${ROOT}/target/native/cugraph-install/lib:${ROOT}/target/native/cuml-install/lib:${ROOT}/target/native/cugraph-build"

readonly REQUIRED_CARGO_HACK_VERSION=0.6.45
NIGHTLY_TOOLCHAIN=$(<.config/policies/nightly-toolchain.txt) || exit 2
readonly NIGHTLY_TOOLCHAIN
readonly GPU_LOCK=/tmp/cudf-gpu.lock

usage() {
  cat <<'USAGE'
Usage: bash scripts/check_all.sh [--fast | --native-free]

  (no options)   Full pre-merge gate: policy, tests, static checks, hygiene.
  --fast         Policy checks, rustfmt, and CPU tests. Partial: never full
                 validation.
  --native-free  Policy checks, rustfmt, and DOCS_RS=1 lint, rustdoc, MSRV and
                 packaging checks, plus the tests of packages that link no
                 native library. Needs no GPU or native build. Partial: never
                 full validation.

Each phase logs to target/check-all/run.*/<phase>.log, or to
CHECK_ALL_PHASE_LOG_DIR when set. target/check-all/latest points at the newest
run; its summary.tsv is rewritten whenever a phase starts or finishes.

Use ALGEON_TEST_CASES with focused cargo nt commands. Full and --fast checks
require it to be unset or empty.
USAGE
}

mode=full
case "$*" in
  '') ;;
  --fast) mode=fast ;;
  --native-free) mode=native-free ;;
  -h | --help) usage; exit 0 ;;
  *) echo "ERROR: unknown arguments: $*" >&2; usage >&2; exit 2 ;;
esac

if [[ "${mode}" != native-free && -n "${ALGEON_TEST_CASES:-}" ]]; then
  echo "ERROR: ALGEON_TEST_CASES must be unset or empty for ${mode} checks. Use it with a focused cargo nt command." >&2
  exit 2
fi

require_version() {
  local expected=$1 install=$2 actual
  shift 2
  actual=$("$@" 2>&1 | head -n 1)
  if [[ "${actual%% (*}" != "${expected}" ]]; then
    echo "ERROR: requires '${expected}', got '${actual}'. Install it with: ${install}" >&2
    exit 2
  fi
}
if ! cargo nextest show-config version; then
  echo "ERROR: check the nextest version requirement in .config/nextest.toml. Install with cargo install --locked cargo-nextest" >&2
  exit 2
fi
if [[ "${mode}" != fast ]]; then
  require_version "cargo-hack ${REQUIRED_CARGO_HACK_VERSION}" \
    "cargo install --locked --version ${REQUIRED_CARGO_HACK_VERSION} cargo-hack" cargo hack --version
fi
if [[ "${mode}" == full ]]; then
  # The public API snapshots record the cargo-public-api build that wrote them.
  public_api_version=$(sed -n 's/^cargo-public-api: //p' .config/policies/public-api/TOOLCHAIN.txt)
  require_version "${public_api_version}" \
    "cargo install --locked --version ${public_api_version##* } cargo-public-api" cargo public-api --version
fi
if ! python3 -c 'import tomllib, yaml' 2>/dev/null; then
  echo "ERROR: policy checks need Python 3.11 or newer with PyYAML. Install it with: sudo apt-get install python3-yaml" >&2
  exit 2
fi

if [[ "${mode}" == native-free ]]; then
  export DOCS_RS=1 CARGO_TARGET_DIR="${ROOT}/target/native-free"
else
  unset DOCS_RS
fi

# The whole merged config, because `config get env` fails on a host whose
# Cargo configuration has no [env] table, such as a hosted CI runner.
cargo "+${NIGHTLY_TOOLCHAIN}" -Z unstable-options config get --format toml --show-origin \
  | python3 scripts/ci/cargo_toolchain_environment.py || exit 2
echo "check_all: LD_LIBRARY_PATH=${LD_LIBRARY_PATH}"

mkdir -p target/check-all || exit 2
if [[ -n "${CHECK_ALL_PHASE_LOG_DIR:-}" ]]; then
  mkdir -p "${CHECK_ALL_PHASE_LOG_DIR}" || exit 2
  LOG_DIR=$(cd "${CHECK_ALL_PHASE_LOG_DIR}" && pwd)
else
  LOG_DIR="${ROOT}/$(mktemp -d target/check-all/run.XXXXXX)" || exit 2
fi
ln -sfn "${LOG_DIR}" target/check-all/latest

# Content identity of a checkout: HEAD, tracked changes, and untracked files.
tree_identity() {
  local dir=$1
  {
    git -C "${dir}" rev-parse HEAD
    git -C "${dir}" diff --no-ext-diff --no-renames --binary HEAD
    git -C "${dir}" ls-files --others --exclude-standard -z | (cd "${dir}" && xargs -0 -r sha256sum --)
  } 2>&1 | sha256sum | cut -d ' ' -f 1
}

# The gate result only describes the source it started with, so every
# submodule's content is part of the identity compared at the end.
source_identity() {
  local path identity
  identity="root=$(tree_identity "${ROOT}")"
  while read -r path; do
    identity+=" ${path}=$(tree_identity "${ROOT}/${path}")"
  done < <(git -C "${ROOT}" submodule status --recursive | awk '{ print $2 }')
  printf '%s\n' "${identity}"
}

# The qualification verifier compares gitlink revisions with run artifacts.
gate_source_identity() {
  local root_revision state gitlinks="" entry marker revision path
  root_revision=$(git -C "${ROOT}" rev-parse HEAD)
  state=clean
  [[ -z "$(git -C "${ROOT}" status --porcelain --untracked-files=all --ignore-submodules=none)" ]] || state=dirty
  while IFS= read -r entry; do
    marker=${entry:0:1}
    read -r revision path _ <<< "${entry:1}"
    [[ "$marker" == " " ]] && marker='='
    [[ -z "$gitlinks" ]] || gitlinks+=","
    gitlinks+="${marker}${revision}@${path}"
  done < <(git -C "${ROOT}" submodule status)
  printf 'root=%s:%s gitlinks=%s\n' "$root_revision" "$state" "$gitlinks"
}

POLICY_SCRIPTS=(
  scripts/ci/tests/check_cpu_packaging_tests.sh
  scripts/ci/check_single_brand.sh
  scripts/build/check_build_support.sh
  scripts/ci/tests/check_dependency_direction_tests.sh
  scripts/ci/tests/check_native_sources_tests.sh
  scripts/ci/tests/check_clean_target_artifacts_tests.sh
  scripts/ci/tests/check_new_worktree_tests.sh
  scripts/ci/tests/check_pass_as_skip_policy_tests.sh
  scripts/ci/tests/check_public_api_surface_tests.sh
  scripts/ci/tests/check_public_api_consumers_tests.sh
  scripts/ci/tests/check_nextest_gpu_lock_tests.sh
  scripts/ci/tests/check_prose_slop_tests.sh
  scripts/ci/check_prose_slop.sh
  scripts/ci/tests/check_cugraph_example_ddl_tests.sh
  scripts/ci/check_cugraph_example_ddl.sh
  scripts/ci/tests/check_docker_scripts_tests.sh
  scripts/ci/check_docker_scripts.sh
  scripts/ci/tests/check_publish_image_tests.sh
  scripts/ci/tests/check_check_all_tests.py
  scripts/ci/tests/check_single_brand_tests.py
  scripts/ci/tests/check_third_party_data_tests.py
  scripts/ci/check_third_party_data.py
  scripts/ci/tests/check_release_archives_tests.py
  scripts/ci/tests/check_registry_consumer_tests.py
  scripts/ci/tests/check_nvml_opt_in_tests.py
  scripts/ci/tests/check_test_layout_tests.py
)

policy_scripts() {
  local script runner status=0 start
  if [[ "${mode}" == fast ]]; then
    POLICY_SCRIPTS+=(scripts/ci/check_test_layout.py)
  fi
  for script in "${POLICY_SCRIPTS[@]}"; do
    runner=bash
    [[ ${script} == *.py ]] && runner=python3
    start=${SECONDS}
    echo "==> ${script}"
    "${runner}" "${script}" || { echo "FAIL: ${script}"; status=1; }
    echo "<== ${script} $((SECONDS - start))s"
  done
  return "${status}"
}

clippy() {
  nice -n 10 cargo clippy --workspace --all-targets --all-features --locked --message-format=json-render-diagnostics -- -D warnings \
    >"${LOG_DIR}/clippy-all-features.jsonl" || return $?
  # These owners have source files selected only when native features are off.
  nice -n 10 cargo clippy -p algeon-query-engine -p algeon --all-targets --no-default-features --locked \
    --message-format=json-render-diagnostics -- -D warnings >"${LOG_DIR}/clippy-feature-off.jsonl"
}

checked_bindings() {
  local component status=0
  for component in cudf cugraph cuvs cuml; do
    bash scripts/dev/bindings.sh "${component}" --check || status=1
  done
  return "${status}"
}

test_build() {
  cargo metadata --all-features --format-version 1 --locked >"${LOG_DIR}/cargo-metadata.json" || return $?
  cargo nextest list --workspace --all-features --locked --cargo-metadata "${LOG_DIR}/cargo-metadata.json" \
    --list-type binaries-only --message-format json >"${LOG_DIR}/binaries-metadata.json"
}

gate_tests() {
  local config="${LOG_DIR}/nextest.toml"
  # Only override the output directory. The repository config still owns the profile.
  python3 -c '
import json
import sys

print("[store]")
print("dir = " + json.dumps(sys.argv[1], ensure_ascii=False).replace("\x7f", r"\u007f"))
' "${LOG_DIR}" >"${config}" || return $?
  cargo nextest run --color never -P gate --tool-config-file "check-all:${config}" \
    --cargo-metadata "${LOG_DIR}/cargo-metadata.json" --binaries-metadata "${LOG_DIR}/binaries-metadata.json"
}

doctests() {
  NEXTEST_TEST_GROUP=gpu scripts/ci/nextest_gpu_lock.sh "${GPU_LOCK}" \
    cargo test --workspace --all-features --locked --doc --no-fail-fast
}

# The canonical feature-isolation matrix
# (cargo hack check --workspace --each-feature --exclude-features default
# --all-targets --locked --keep-going) split into package shards with their own
# target directories. The union check fails closed when a workspace member has
# no shard.
FEATURE_ISOLATION_SHARDS=(
  "tools"
  "algeon workloads datafusion-facade-consumer algeon-interop"
  "algeon-query-runtime algeon-query-planning"
  "algeon-query-engine algeon-cudf algeon-cudf-sys algeon-build-support"
  "algeon-cuml algeon-cuml-sys"
  "algeon-server algeon-iceberg algeon-cugraph-sys"
  "examples bench algeon-cugraph algeon-cuvs algeon-cuvs-sys"
)

feature_matrix() {
  local selection=$1 pkg
  local -a args=()
  shift
  if [[ ${selection} == --workspace ]]; then
    args+=(--workspace)
  else
    for pkg in ${FEATURE_ISOLATION_SHARDS[selection]}; do args+=(-p "${pkg}"); done
  fi
  nice -n 10 cargo hack check "${args[@]}" --each-feature --exclude-features default --all-targets --locked --keep-going "$@"
}

feature_isolation() {
  local shards="${LOG_DIR}/feature-isolation" index status=0 expected
  local -a pids=()
  mkdir -p "${shards}" || return 1
  if ! expected=$(feature_matrix --workspace --print-command-list | LC_ALL=C sort) || [[ -z "${expected}" ]]; then
    echo "FAIL: cannot enumerate the canonical feature-isolation checks"
    return 1
  fi
  for index in "${!FEATURE_ISOLATION_SHARDS[@]}"; do
    feature_matrix "${index}" --print-command-list || exit 1
  done | LC_ALL=C sort >"${shards}/union.txt" || return 1
  if ! diff <(printf '%s\n' "${expected}") "${shards}/union.txt"; then
    echo "FAIL: sharded feature-isolation checks differ from the canonical command list"
    return 1
  fi
  for index in "${!FEATURE_ISOLATION_SHARDS[@]}"; do
    CARGO_TARGET_DIR="${ROOT}/target/check-all/feature-isolation-shard-${index}" CARGO_BUILD_JOBS=6 \
      feature_matrix "${index}" >"${shards}/shard-${index}.log" 2>&1 &
    pids+=($!)
  done
  for index in "${!pids[@]}"; do
    if ! wait "${pids[index]}"; then
      echo "FAIL: feature-isolation shard ${index} (${FEATURE_ISOLATION_SHARDS[index]}): ${shards}/shard-${index}.log"
      status=1
    fi
  done
  # The same per-package selections must not resolve NVML unless they select nvml.
  python3 scripts/ci/check_nvml_opt_in.py || status=1
  return "${status}"
}

# Clippy, then orphan-source verification over its streams, then strict rustdoc.
lint_and_docs() {
  if run clippy clippy; then
    run orphan-sources python3 scripts/ci/check_test_layout.py "${ROOT}" \
      --clippy-artifacts "${LOG_DIR}/clippy-all-features.jsonl" \
      --clippy-artifacts "${LOG_DIR}/clippy-feature-off.jsonl"
  else
    printf '%s\n' 'SKIP: orphan-source verification requires successful clippy streams.' >"${LOG_DIR}/orphan-sources.log"
    record orphan-sources 'SKIP(clippy-failed)' - -
  fi
  RUSTDOCFLAGS="${RUSTDOCFLAGS:+${RUSTDOCFLAGS} }-D warnings" run rustdoc nice -n 10 cargo doc --workspace --all-features --locked --no-deps --keep-going
}

# Lints the shipped server as packaged: only the algeon_server binary
# with server.features from the packaging policy. Selecting no tests, examples,
# or other members keeps dev-dependencies from enabling test-hooks, which the
# --all-features lanes always enable.
shipped_clippy() {
  local features
  features=$(python3 scripts/build/cpu_packaging_policy.py shipped-features) || return 1
  nice -n 10 cargo clippy --manifest-path crates/algeon-server/Cargo.toml --bin algeon_server --no-default-features \
    --features "${features}" --locked -- -D warnings
}

# Tests of the packages that native_free_packages.py finds in this run's
# metadata. Every other test binary links the native installs.
native_free_tests() {
  local metadata="${LOG_DIR}/native-free-metadata.json" packages package
  local -a args=()
  cargo metadata --all-features --format-version 1 --locked >"${metadata}" || return $?
  packages=$(python3 scripts/ci/native_free_packages.py "${metadata}") || return $?
  for package in ${packages}; do args+=(-p "${package}"); done
  echo "native-free test packages: ${packages//$'\n'/ }"
  cargo nextest run --locked --all-features "${args[@]}"
}

if [[ "${mode}" == full ]]; then
  PHASES=(gate rustfmt native-sources checked-bindings policy-scripts test-build tests doctests clippy orphan-sources rustdoc
    public-api-surface feature-isolation shipped-clippy msrv docsrs-native-free public-api-consumers publication-policy)
elif [[ "${mode}" == native-free ]]; then
  PHASES=(gate rustfmt native-sources policy-scripts clippy orphan-sources rustdoc native-free-tests shipped-clippy msrv
    docsrs-native-free public-api-consumers publication-policy)
else
  PHASES=(gate rustfmt native-sources policy-scripts cpu-tests)
fi

# Phases finish concurrently, so each owns a row file and summary.tsv is
# re-rendered from all of them under a lock.
record() {
  local phase=$1 status=$2 started=$3 duration=$4
  {
    flock 9
    printf '%s\t%s\t%s\t%s\t%s\n' "${phase}" "${status}" "${started}" "${duration}" "${LOG_DIR}/${phase}.log" \
      >"${LOG_DIR}/.${phase}.row"
    [[ "${status}" == PENDING ]] && return
    {
      printf 'phase\tstatus\tstarted\tduration\tlog\n'
      cat "${ROWS[@]}"
    } >"${LOG_DIR}/summary.tsv.tmp" && mv "${LOG_DIR}/summary.tsv.tmp" "${LOG_DIR}/summary.tsv"
    if [[ "${phase}" != gate ]]; then
      printf 'check_all: phase=%s status=%s duration=%s log=%s\n' \
        "${phase}" "${status}" "${duration}" "${LOG_DIR}/${phase}.log"
    fi
  } 9>"${LOG_DIR}/.summary.lock"
}

run() {
  local phase=$1 started start=${SECONDS} status
  started=$(date +%T)
  shift
  record "${phase}" RUNNING "${started}" -
  "$@" >"${LOG_DIR}/${phase}.log" 2>&1
  status=$?
  record "${phase}" "$([[ ${status} -eq 0 ]] && echo PASS || echo "FAIL(${status})")" "${started}" "$((SECONDS - start))s"
  return "${status}"
}

nextest_rerun() {
  local phase=$1 command=$2 run_id
  run_id=$(sed -nE 's/^ *Nextest run ID ([[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}) with nextest profile: .*$/\1/p' "${LOG_DIR}/${phase}.log")
  # Nextest prints a run ID even when recording is disabled.
  if [[ -n "${run_id}" ]] && cargo nextest store info --no-pager "${run_id}" >/dev/null 2>&1; then
    printf 'Rerun from this recording: %s -R %s\n' "${command}" "${run_id}"
  else
    printf 'Repeat this test selection: %s\n' "${command}"
  fi
}

ROWS=()
for phase in "${PHASES[@]}"; do
  ROWS+=("${LOG_DIR}/.${phase}.row")
  record "${phase}" PENDING - -
done
gate_started=$(date +%T)
gate_start=${SECONDS}
record gate RUNNING "${gate_started}" -
echo "check_all: mode=${mode} logs=${LOG_DIR}"
source_start=$(source_identity)
if [[ "${mode}" == full ]]; then echo "CHECK SOURCE START: $(gate_source_identity)"; fi

run rustfmt bash scripts/dev/fmt.sh --check &
run native-sources bash scripts/ci/check_native_sources.sh &
run policy-scripts policy_scripts &
if [[ "${mode}" == full ]]; then
  run checked-bindings checked_bindings &
  if run test-build test_build; then
    { run tests gate_tests; run doctests doctests; } &
  else
    printf '%s\n' 'SKIP: nextest execution requires a successful test build.' >"${LOG_DIR}/tests.log"
    record tests 'SKIP(test-build-failed)' - -
    run doctests doctests &
  fi
  CARGO_TARGET_DIR="${ROOT}/target/check-all/shipped-clippy" run shipped-clippy shipped_clippy &
  export DOCS_RS=1 CARGO_TARGET_DIR="${ROOT}/target/native-free"
  lint_and_docs &
  CARGO_TARGET_DIR="${ROOT}/target/check-all/public-api" \
    run public-api-surface nice -n 10 bash scripts/ci/check_public_api_surface.sh check --all-features &
  run feature-isolation feature_isolation &
  CARGO_TARGET_DIR="${ROOT}/target/check-all/msrv" \
    run msrv nice -n 10 cargo hack check --workspace --all-features --locked --rust-version --workspace-behavior=cargo &
  run docsrs-native-free nice -n 10 bash scripts/ci/check_docsrs_native_free.sh \
    --target-dir "${XDG_CACHE_HOME:-${HOME}/.cache}/algeon/docsrs" &
  run public-api-consumers nice -n 10 python3 scripts/ci/check_public_api_consumers.py "${ROOT}" .config/policies/public-api \
    target/check-all/public-api-consumers &
  run publication-policy python3 scripts/ci/check_workspace_publication.py &
elif [[ "${mode}" == native-free ]]; then
  run publication-policy python3 scripts/ci/check_workspace_publication.py &
  # Compilation runs one phase at a time to stay within a hosted runner's
  # four cores and 16 GB of memory.
  { lint_and_docs
    run native-free-tests native_free_tests
    run shipped-clippy shipped_clippy
    run msrv nice -n 10 cargo hack check --workspace --all-features --locked --rust-version --workspace-behavior=cargo
    run docsrs-native-free nice -n 10 bash scripts/ci/check_docsrs_native_free.sh
    run public-api-consumers nice -n 10 python3 scripts/ci/check_public_api_consumers.py "${ROOT}" .config/policies/public-api \
      target/check-all/public-api-consumers; } &
else
  run cpu-tests cargo nt --color never -E 'not group(gpu) & not group(gpu-exclusive)' &
fi
wait

status=0
if [[ "${mode}" == full ]]; then echo "CHECK SOURCE END: $(gate_source_identity)"; fi
if [[ "$(source_identity)" != "${source_start}" ]]; then
  echo "ERROR: the source changed while the gate ran; its results do not describe the current source." >&2
  status=1
fi

echo
failures=
failed_phases=()
for phase in "${PHASES[@]:1}"; do
  IFS=$'\t' read -r _ result _ duration log <"${LOG_DIR}/.${phase}.row"
  printf '%-20s %-10s %6s\n' "${phase}" "${result}" "${duration}"
  [[ "${result}" == PASS ]] && continue
  status=1
  failures+="${phase}: ${log}"$'\n'
  [[ "${result}" == FAIL\(* ]] && failed_phases+=("${phase}")
done

if [[ -n "${failures}" ]]; then
  echo
  echo "FAILED PHASES"
  printf '%s' "${failures}"
  for phase in "${failed_phases[@]}"; do
    case "${phase}" in
      tests | cpu-tests | native-free-tests) ;;
      *) continue ;;
    esac
    echo
    echo "--- ${phase}: nextest summary ---"
    summary=$(awk '/^ *Summary \[/ { found = 1 } found' "${LOG_DIR}/${phase}.log" | head -n 40)
    # A build failure ends before nextest prints a summary.
    printf '%s\n' "${summary:-$(tail -n 40 "${LOG_DIR}/${phase}.log")}" \
      | sed '/^(hint: cargo nextest run -R latest to rerun failing tests)$/d'
    if [[ "${phase}" == tests ]]; then
      nextest_rerun "${phase}" 'cargo nt -P gate'
    elif [[ "${phase}" == cpu-tests ]]; then
      nextest_rerun "${phase}" "cargo nt -E 'not group(gpu) & not group(gpu-exclusive)'"
    fi
  done
fi

if [[ ${status} -eq 0 ]]; then
  record gate PASS "${gate_started}" "$((SECONDS - gate_start))s"
  [[ "${mode}" == full ]] && echo "OK: full pre-merge gate passed." \
    || echo "OK: ${mode} checks passed. PARTIAL: this is not full pre-merge validation."
else
  record gate FAIL "${gate_started}" "$((SECONDS - gate_start))s"
  echo "FAIL: $([[ "${mode}" == full ]] && echo "full pre-merge gate" || echo "${mode} checks") reported problems."
fi
exit "${status}"
