#!/usr/bin/env bash
# Create an isolated algeon worktree, including native sources and
# build/install directories.
#
# Usage:
#   scripts/dev/new_worktree.sh <name> [base-ref]
#
#   <name>     short tag used for the branch and worktree dir
#   [base-ref] branch/sha to fork from (default: main)
#
# Result:
#   - worktree at ../algeon-wt-<name>
#   - new branch wt/<name> tracking the base ref
#   - recursive native-source submodules at their pinned revisions
#   - isolated CARGO_TARGET_DIR and native artifacts under the worktree
#   - .envrc.sh inside the worktree that exports the right env vars

set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "usage: $0 <name> [base-ref]" >&2
    exit 2
fi

name="$1"
base_ref="${2:-main}"

if [[ ! "$name" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "error: name must match [a-zA-Z0-9_-]+" >&2
    exit 2
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
parent_dir="$(dirname "$repo_root")"

worktree_path="$parent_dir/algeon-wt-$name"
branch="wt/$name"

if [[ -e "$worktree_path" ]]; then
    echo "error: $worktree_path already exists" >&2
    exit 1
fi

echo "==> Creating worktree at $worktree_path (branch $branch from $base_ref)"
git -C "$repo_root" worktree add -b "$branch" "$worktree_path" "$base_ref"
git -C "$worktree_path" submodule update --init --recursive

worktree_path="$(cd "$worktree_path" && pwd -P)"
target_dir="$worktree_path/target"
mkdir -p "$target_dir"

envrc="$worktree_path/.envrc.sh"
{
    cat <<'EOF'
# Source this file when working in this worktree:
#   source .envrc.sh
EOF
    printf '\nexport ALGEON_ROOT=%q\nexport CARGO_TARGET_DIR=%q\n\n' "$worktree_path" "$target_dir"
    # Copy the reset so older base refs can use the generated shell file.
    cat "$script_dir/reset_native_environment.sh"
    printf '\nPS1_WT_TAG=%q\n' "(wt:$name) "
    cat <<'EOF'
case "${PS1:-}" in
    *"$PS1_WT_TAG"*) ;;
    *) PS1="$PS1_WT_TAG${PS1:-}" ;;
esac
EOF
} >"$envrc"

chmod +x "$envrc"

cat <<EOF

==> Done.

Worktree:        $worktree_path
Branch:          $branch  (forked from $base_ref)
CARGO_TARGET_DIR: $target_dir
Native artifacts: $target_dir/native

Next steps:
  cd $(printf '%q' "$worktree_path")
  source .envrc.sh
  Build the native libraries and Rust workspace as shown in website/docs/build/from-source.md.

The component crates, native gitlinks, Cargo target, and mutable native
build/install directories are all isolated inside this worktree.

GPU is a single resource. Serialize benchmark/execution runs across
worktrees with e.g. \`flock /tmp/cudf-gpu.lock cargo run --release --all-features ...\`.
EOF
