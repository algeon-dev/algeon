# Working in Algeon

Read the `AGENTS.md` files along each target path before editing. Component
guides link to native and safety contracts. For build, CI or packaging work
anywhere in the checkout, also read [scripts/AGENTS.md](scripts/AGENTS.md).

- Trace the behavior from a caller to its owner. Fix runtime, interop, FFI
  and discovery gaps there. Before adding an operator, locate the owners of
  its allocation, facts, lifetime, diagnostics and tests.
- Start with a working end-to-end change. Reuse existing capabilities before
  adding dependencies, flags or fallback paths. Each branch needs a supported
  input or failure mode. Check callers before deleting a path.
- Preserve unrelated edits, submodule state, generated output and build
  caches. Never clean or rebuild native trees as a troubleshooting shortcut.
- Ask before expanding scope or changing an unrequested public contract.
  Follow [AI-assisted contributions](CONTRIBUTING.md#ai-assisted-contributions)
  when preparing changes for review.

## Contract sources

Read the rows that apply. Change the owner document, implementation and
affected tests together. Link to a contract wherever else it is needed.

| Task | Required source |
| --- | --- |
| Query crate or GPU component ownership, dependencies, runtimes or threads | [Module boundaries](website/docs/design/index.mdx#crates-and-ownership) and [Runtimes and threads](website/docs/design/index.mdx#runtimes-and-threads) |
| Native operators, lowering, planning reports or schedules | [Native lowering](website/docs/design/native-lowering.mdx) and [GPU execution](website/docs/design/gpu-execution.mdx) |
| Admission, allocation, attempt lifecycle, worker pools, cancellation, resident facts or metrics | [Memory and query lifetime](website/docs/design/memory-and-query-lifetime.mdx) |
| Error types, mappings or DataFusion error boundaries | [Error ownership](website/docs/design/error-ownership.mdx) and [Handling errors](website/docs/integration/handling-errors.mdx) |
| Workspace manifests, publication or native builds | [Workspace and publication contracts](scripts/test-harness.md#workspace-and-publication-contracts), [Build overview](website/docs/build/overview.md) and [Prerequisites](website/docs/build/prerequisites.md) |
| Third-party data, NOTICE or license terms | [Third-party data](scripts/test-harness.md#third-party-data) |
| Running checks | [Tests](website/docs/build/tests.md) |
| Adding or moving tests | [Test layout](scripts/test-harness.md#test-layout) |
| Maintaining validation scripts | [Test harness](scripts/test-harness.md) |

Machine-readable configuration and owner-crate constants/rustdoc define exact
values and API signatures. Reconcile discrepancies with the linked contracts
before changing behavior; drafts, blog posts and examples are not normative.

## Rust conventions

- Place each import with the code that consumes it and gate it with that
  code's `cfg`. Production imports go in the file's top `use` block. Imports
  read only by tests go inside each consuming test module, even when several
  test modules repeat them; a `#[cfg(test)]` seam in the parent module keeps
  its gated import in the top block.
- Reach variants and associated functions through the imported type.
- Use `super::` only for the direct parent; use `crate::` above it.
- On name collisions, the local item keeps the bare name and foreign items
  take an origin prefix, such as `CudfDataType`, `ArrowDataType` or
  `DataFusionResult`. Prefix both sides when both are foreign. The local
  `Result` stays bare; write `std::result::Result` inline only when its arity
  differs.
- Inline paths are otherwise limited to visibility qualifiers, attributes,
  doc links, calls through imported modules, sibling private modules and enum
  translation matches.
- Explain non-obvious invariants, safety constraints and external quirks in
  comments. Document observable behavior in public rustdoc. Each explicit
  production `drop()` needs a line explaining why scope exit is too late.

## Deslop

Use [deslopify](.agents/skills/deslopify/SKILL.md) for simplification reviews,
test consolidation or prose cleanup. A survey is read-only unless the request
includes implementation. Keep technical claims tied to inputs and evidence.
Avoid em dashes, slogans and human intentions attributed to software.
For GPU execution, physical optimization or CUDA memory, read the
[domain writing guide](.config/policies/algeon_domain_anti_slop.md).

## Validation

Use [algeon-validation](.agents/skills/algeon-validation/SKILL.md) to select
checks and diagnose failures. Stop after focused lint and behavior tests
pass. Reserve the full gate for pre-merge validation or an explicit request.
Reviews and prose-only changes need no Cargo or GPU checks unless requested.
Report evidence, gaps and open decisions. Cleanup requires separate approval;
`bash scripts/dev/clean_target_artifacts.sh` alone only reports candidates.

## Writing tests

- Extend the closest behavior test. Preserve distinct inputs, error kinds,
  feature coverage and isolation when merging cases. Coordinate concurrent
  tests with events or controlled scheduling where possible.
- Require a concrete regression or invariant. Skip type guarantees, private
  representations and literal copies of the implementation. Keep a new test
  only if reverting the change makes it fail.

## Public contracts

- Reports, TSV families, metrics, and native execution-plan wrappers are
  contracts. Update each format atomically in place with its workspace
  consumers, goldens and fixtures; retain no legacy shapes, version-dependent
  readers or invented values for removed behavior. Format identifiers, fields
  and headers carry no version numbers; fingerprint domain tags are hash inputs
  and exempt.
- Preserve workload environment variables and item shapes.
