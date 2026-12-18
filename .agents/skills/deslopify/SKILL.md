---
name: deslopify
description: Review or simplify Algeon code, tests, validation tooling and technical prose. Use for deslop requests, duplication audits or implementation of selected findings.
---

# Simplification review

For a survey, inspect the requested revision or the current checkout without
editing it or writing report files. Give the short SHA, relevant local changes
and scope. For an implementation request, apply the requested improvements
after verifying them. A separate approval round is unnecessary unless the
scope or a public contract would change.

## Follow the behavior

Pick a coherent path through the [contract owners](../../../AGENTS.md#contract-sources).
Trace a caller through its feature selection and failure path to an observable
result. Compare the current design with what the owner already provides.

- **Code:** Identify a redundant conversion, parallel policy or state that
  cannot occur. Check history before removing FFI guards, cleanup ordering or
  device checks. Keep local code when sharing it would require mode switches.
- **Tests:** Compare the entry point, fixture, assertion, feature set and
  isolation requirement. Two tests with the same expected value can exercise
  different adapters. Keep the owner case when both call the same helper
  directly. Follow [test layout](../../../scripts/test-harness.md#test-layout)
  before grouping GPU cases.
- **Harness:** Start with a completed run's `summary.tsv`. Trace the longest
  chain through phase logs. Separate a rebuild or lock wait from test time.
  Compare selected cases and commands before and after changing scheduling.
- **Prose:** Check claims against the owner and remove unsupported conclusions.
  Use the [GPU writing guide](../../../.config/policies/algeon_domain_anti_slop.md)
  for engine work. The prose checker covers wording and front matter only.

## Deliver evidence

Rank findings by observable cost or risk. For each, name the source and caller,
the simpler alternative, behavior at risk and the check that would distinguish
the two. Separate suspected bugs from reproduced failures. Omit cosmetic churn;
an empty list is valid. Similarity reports are leads, never deletion criteria.

For edits, verify the affected boundaries with
[algeon-validation](../algeon-validation/SKILL.md). Report the retained
coverage and any assumptions that still need a device or external service.
