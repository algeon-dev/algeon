---
name: algeon-validation
description: Select Algeon tests, investigate gate failures or slow phases, and verify pre-merge runs. Use for Rust, native, CI and documentation changes.
---

# Algeon validation

Inspect `git status --short` and the relevant diff. Match the affected
contract to the smallest check below. See [Tests](../../../website/docs/build/tests.md)
for the build shell, loader paths and exact commands.

| Change | First check |
| --- | --- |
| Review only | Read callers and owner contracts. No build. |
| Docs or skills | Check links and examples. Run `bash scripts/ci/check_prose_slop.sh PATH...` on the edited files, including new files. |
| Script or CI policy | Use the [script map](../../../scripts/README.md) to find its self-test. For scheduling run `python3 scripts/ci/tests/check_check_all_tests.py`. |
| Rust | Run `cargo nt -E 'binary_id(PACKAGE::TARGET) & test(NAME)'` or `cargo nt -E 'package(PACKAGE)'`, then workspace formatting and clippy. |
| Native boundary | Read the component guide. Verify the relevant binding or ABI check and exercise the real consumer with the configured native prefixes. |

Use `cargo nt` filtersets to reuse the workspace all-features build. Use
`rdeps(PACKAGE)` when callers are affected. For a named table, combine the
table filter with `ALGEON_TEST_CASES` and clear it after the focused run.
Stop at [the requested scope](../../../AGENTS.md#validation). `--fast` still
links native binaries. `--native-free` runs the hosted subset.

## Diagnose a run

1. For pre-merge validation run `bash scripts/check_all.sh` once. Follow the
   printed run directory, since `target/check-all/latest` can change. Read
   `summary.tsv` and the failing phase log. Check the process before relaunching.
2. For build delays inspect Cargo lock messages, compiler activity and native
   selectors. For slow tests inspect `target/nextest/gate/junit.xml` from the
   matching run. See [harness internals](../../../scripts/test-harness.md#harness-internals)
   for GPU locking. Never wrap nextest or the gate in another GPU lock.
3. Repeat the original filterset with `-R latest` for a recorded failure.
   Report the command and result, including missing dependencies. Focused,
   failure-only and subset runs are partial. Only a passing full run on the
   final source qualifies. Include native prefixes, loader paths and GPU
   environment for native runs.
