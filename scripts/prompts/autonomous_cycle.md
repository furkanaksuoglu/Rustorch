# One bounded Rustorch engineering cycle

Read AGENTS.md, PLAN.md, PARITY_MATRIX.md, PROGRESS.md and the task acceptance criteria. Use the existing native Rust code, optional Python binding, and official pinned PyTorch 2.9.1 reference. Target only the registered task. Preserve all existing test bodies and tolerances.

Implement the smallest coherent native change and associated new independent differential and Rust integration tests. Use only the task's permitted paths. Maintain memory safety, checked shapes, deterministic semantics and explicit backend/dtype limitations. Register real official torch reference calls using the existing differential fixture. No feature is fully verified from a narrow scenario.

The trusted controller owns tests, official compatibility records, logs, state, commit, remote publication, scheduling and quota tracking. Do not alter protected automation, verification definitions, dependency configuration, existing tests, credentials, Git refs, remotes, or official logs. Do not launch other agents, daemons, external account flows, or publishing tools. Respect the supplied sandbox and account limits.

Run applicable local checks when available. Report Task, Design Decisions, Changed Files, Tests and Benchmarks, Known Limitations, and Next Suggested Task. Explain the proposed compatibility/roadmap update; the trusted verifier independently decides the recorded result.
