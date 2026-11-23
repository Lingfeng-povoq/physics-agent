# Project instructions

This repository is a scaffold for a parton distribution function (PDF) research
agent. NNPDF is the initial technical reference. Future research-group PDF sets,
analysis tools, or fitting codes may be connected; their formats are not known.
The first executable scientific task has not been selected.

- Keep changes within the user's requested scope; preserve the lightweight scaffold.
- Follow the module boundaries in `docs/architecture.md`.
- Separate PDF sources from analysis backends and fitting backends. A PDF grid does not imply that the fit can be reproduced.
- Reuse verified upstream APIs, CLIs and runcards; record the exact software and data versions used.
- Record PDF conventions, units, flavour basis, member semantics, uncertainty prescription, theory settings and input/output definitions.
- Keep numerical calculations in independently callable code; put procedural guidance in skills and reference documents.
- Add validation appropriate to the scientific claim. Distinguish software execution, numerical convergence, and physics validation.
- Label templates and unimplemented capabilities explicitly. Do not invent results or describe unrun checks as passed.
- Keep secrets, large datasets, private PDF assets and run outputs out of version control. Apply the research group's sharing rules to any internal inputs and derived outputs.
- Do not choose a license, publish a package, or introduce a domain-specific dependency without a task that calls for it.
