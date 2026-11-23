# Project instructions

This repository provides an executable parton distribution function (PDF)
research toolkit for an external agent harness. NNPDF is the initial technical
reference. Two pilot backends are implemented: published PDF comparisons and
dataset chi-squared analysis. Future PDF sources and fitting codes may be
connected; a full fitting workflow and an internal LLM loop are not implemented.

- Keep changes within the user's requested scope; preserve independently callable scientific tools.
- Follow the module boundaries in `docs/architecture.md`.
- Separate PDF sources from analysis backends and fitting backends. A PDF grid does not imply that the fit can be reproduced.
- Reuse verified upstream APIs, CLIs and runcards; record the exact software and data versions used.
- Record PDF conventions, units, flavour basis, member semantics, uncertainty prescription, theory settings and input/output definitions.
- Keep numerical calculations in independently callable code; put procedural guidance in skills and reference documents.
- Add validation appropriate to the scientific claim. Distinguish software execution, numerical convergence, and physics validation.
- Label templates and unimplemented capabilities explicitly. Do not invent results or describe unrun checks as passed.
- Keep secrets, large datasets, private PDF assets and run outputs out of version control. Apply the research group's sharing rules to any internal inputs and derived outputs.
- Do not choose a license, publish a package, or introduce a domain-specific dependency without a task that calls for it.

## Research execution

Read `docs/agent-workflow.md` before carrying out a research task. Use the real
CLI and inspect its artifacts; never infer numerical success from a plan or
from the presence of an output file. Current executable examples are
`configs/nnpdf40-vs31.json` and `configs/atlas-wplus-jet.json`.

- Establish the scientific question, reference target, physical inputs and acceptance criteria before computing.
- Run `doctor`, validate with `plan`, prepare explicitly pinned assets, then run the task and inspect its manifest, result, logs and numerical checks.
- Keep execution status, numerical checks and published-reference validation distinct. `not_assessed` is not a passed reproduction.
- Preserve PDF member semantics, dataset variant, theory ID, cuts and covariance prescription. Do not silently change scientific inputs to make a run succeed.
- Diagnose missing assets, incompatible interfaces or numerical failures from evidence. Fix the responsible layer and start a new run; do not overwrite previous evidence or loosen reference tolerances to obtain a pass.
- Unsupported tasks require implementing and validating a new capability. Do not present a placeholder or a surrogate calculation as the requested physics.
- Record scope: using released PDF grids is not a PDF refit. A dataset-level chi-squared benchmark is not a reproduction of a full global fit.

## Frozen benchmark

The first fixed benchmark is benchmarks/nnpdf-wplus-jet-v1/README.md. Its
contract, input pins, task identity and public reference tolerances are frozen.
Use its independent checker and the separately invoked native validphys output.
Do not edit benchmark definitions or the checker to obtain a pass. Numerical
reproduction and autonomous-agent evaluation are different claims; the latter
has not been performed by defining this benchmark.

Use `physics-agent benchmark nnpdf-wplus-jet-v1 --repository-root .
--assets-dir <cache> --runs-dir <runs>` for the complete frozen workflow. Add
`--offline` when its assets have already been prepared. Read
`docs/benchmark-workflow.md`. The command runs all required stages, invokes the
unchanged independent checker, and writes `workflow.json`, `grade.json` and a
report. Inspect the overall status and the separate calculation, native CLI,
independent-acceptance and reference statuses. A low-level `run` command alone
does not establish complete benchmark acceptance.

On failure, inspect the recorded stage, category and logs. Preserve the failed
attempt. Environment repair and new capabilities require their own work; this
workflow does not silently install dependencies, change scientific settings or
retry indefinitely. For a previous benchmark attempt, read
`docs/resumable-workflow.md` and use `physics-agent resume <workflow-directory>
--repository-root . --offline` when the cache is ready. It creates a new attempt,
reuses only completed stages with matching fingerprints and verified evidence,
and records every reuse/rerun decision. Preserve the original evidence directories.
Use `--from-stage` only to request extra execution, never to bypass invalid inputs.
Do not repeat already satisfied scientific acceptance merely to investigate a
resolved deployment issue unless a concrete remaining task requires it.
A fresh process is not a fresh LLM session and must not be presented as
autonomous-agent evaluation. Stage resumption is not PDF training recovery.
