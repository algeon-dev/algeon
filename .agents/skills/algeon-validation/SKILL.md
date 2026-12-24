---
name: algeon-validation
description: Select Algeon tests, investigate gate failures or slow phases, and verify pre-merge runs. Use for Rust, native, CI and documentation changes.
---

# Algeon validation

Inspect `git status --short` and the relevant diff. Match the affected
contract to the smallest check below. See [Tests](../../../website/docs/build/tests.md)
for the build shell, loader paths and exact commands. For environment issues
run `python3 scripts/dev/doctor.py` from the checkout root.

| Change | First check |
| --- | --- |
| Review only | Read callers and owner contracts. No build. |
| Docs or skills | Check links and examples. Run `bash scripts/ci/check_prose_slop.sh PATH...` on the edited files, including new files. |
| Script or CI policy | Use the [script map](../../../scripts/README.md) to find its self-test. For scheduling run `python3 scripts/ci/tests/check_check_all_tests.py`. |
| Rust | Run `cargo nt -E 'binary_id(PACKAGE::TARGET) & test(NAME)'` or `cargo nt -E 'package(PACKAGE)'`, then `bash scripts/dev/fmt.sh --check` and workspace Clippy. |
| Feature-off Rust | Include the [no-default-features Clippy command](../../../website/docs/build/tests.md#targeted-edit-loops) for `algeon` and `algeon-query-engine`. |
| Nextest grouping | Compare `cargo ntl -E 'group(gpu)'`, `group(gpu-exclusive)` and the CPU selection before and after the edit. |
| Native boundary | Read the component guide. Verify the relevant binding or ABI check and exercise the real consumer with the configured native prefixes. |

Preview a filter with `cargo ntl -E '<filter>'` when unsure of the test name.
Use `rdeps(PACKAGE)` when callers are affected. For a named table, scope the
case selector to one command with `ALGEON_TEST_CASES=... cargo nt -E ...`.
Stop at [the requested scope](../../../AGENTS.md#validation). `--fast` still
links native binaries. `--native-free` runs the hosted subset.

## Diagnose a run

1. For pre-merge validation run `bash scripts/check_all.sh` once. Follow the
   printed run directory, since `target/check-all/latest` can change. Read
   `summary.tsv` and the failing phase log. Check the process before relaunching.
2. For build delays inspect Cargo lock messages, compiler activity and native
   selectors. For slow tests inspect `gate/junit.xml` in the run directory.
   See [harness internals](../../../scripts/test-harness.md#harness-internals)
   for GPU locking. Never wrap nextest or the gate in another GPU lock.
3. For a recorded failure, repeat the original filterset with `-R <run-id>`
   using the ID from that phase log. Omit `-R` without a recording.
   Report the command and result, including missing dependencies. Focused,
   failure-only and subset runs are partial. Only a passing full run on the
   final source qualifies. Include native prefixes, loader paths and GPU
   environment for native runs.
