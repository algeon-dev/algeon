# Writing about GPU queries

Start with the reader's question. Name the operation, the condition that
changes its behavior and the observable result. Cite the owner contract or
the code path that establishes it. Label an inference and say what evidence
would distinguish it from another explanation.

## Check the boundary

- For a plan change, identify the input shape, the rule or lowering step and
  the semantic constraint. Include the relevant plan fragment or rejection
  reason. A supported operator alone cannot establish which path ran.
- For memory, distinguish a grant from a live allocation and bytes retained
  by a pool. Name the device, resource and lifetime relevant to the claim.
  Explain which event or owner permits reuse when streams differ.
- For cancellation or failure, identify the last completed step and the
  caller-visible status. Describe any cleanup still pending at that point.
- For performance, record the command, revision and workload. Compare like
  builds with the same hardware and cache policy. Separate elapsed time from
  overlapping phase durations. Follow the [benchmark guidance](../../website/docs/build/tests.md#acceptance-runs-outside-the-gate)
  for query measurements.

## Edit for a decision

Replace “memory handling is more efficient” with a verifiable statement.
For example, [lane output transfer](../../website/docs/design/gpu-execution.mdx#cuda-streams-and-dependencies)
can describe the event the root stream waits on and when a shared column
still requires a copy. A speedup needs a measurement of that workload.

Keep concrete terminology, units and qualifications. Remove stock contrasts,
promotional claims and unrelated tuning advice. A code comment should explain
why a constraint exists. A user guide should say when the constraint applies.
