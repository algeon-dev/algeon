#!/usr/bin/env bash
# Use the same nightly as the bindings and API checks.
set -euo pipefail

cd "$(dirname "$0")/../.."
exec cargo "+$(<.config/policies/nightly-toolchain.txt)" fmt --all "$@"
