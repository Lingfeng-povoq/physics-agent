---
name: pdf-prepare-inputs
description: "Prepares physical inputs for parton-distribution research: published or internal PDFs, experimental data, covariance, cuts, theory grids and fit resources. Use when a PDF study needs new inputs or changed conventions, independently of process, experiment, PDF family or software backend."
---

# Prepare PDF research inputs

## Read the study requirements

Take the scientific question and required outputs from the user or study record. Prepare only the assets those outputs require. A PDF curve needs different inputs from a hadronic cross section or a new fit.

Read the relevant sections of [physics conventions](../../../skills/references/physics-conventions.md) when fixing definitions.

## Resolve and describe the inputs

1. For each PDF source, record identity/version, hadron, file or callable interface, flavours, x/Q domain, member semantics, uncertainty representation and confidence level. Inspect metadata; do not infer the error prescription from a family name.
2. For each dataset, resolve observable, units, bin boundaries, normalization, published version, selection and systematic correlations. Preserve original point identifiers through cuts and transformations.
3. For theory, identify the required kernels or grids, order, alpha_s, heavy-flavour treatment, masses, scales and corrections. Check compatibility with the PDF and data definitions. Record intentional differences being studied.
4. For fitting or updating, establish the prior/baseline fit, data already included, pseudodata or training inputs, and required evolution resources. Keep training, validation and later assessment roles distinct.
5. Locate each asset through its official source or the authorized internal location. Record its identity and provenance in the study outputs. Apply the task's network and sharing policy.

## Adapt only where needed

Choose an [execution route](../../../skills/references/execution.md). Reuse a suitable loader or data definition. For a new format, specify the smallest conversion or interface needed and validate units, flavour ordering, bin ordering and representative values against the source.

An internal evaluator is not automatically a fitting code. A table of central values is not an uncertainty ensemble. Missing correlations cannot be replaced by diagonal errors without an explicit statistical assumption.

Prepare a new task/runcard for changed inputs. An existing example may illustrate syntax; its dataset, cuts, covariance or reference numbers are not defaults for the new study.

## Deliver to the next step

Provide resolved input locations, metadata, retained-point mapping, theory settings and remaining limitations. Use native configuration where supported and a project task config where that adapter applies. The planning record is not itself an executable CLI config.

Preparation is complete when the chosen calculation can consume the inputs and the transformations needed to interpret its output are recorded. Continue with available independent work when one required asset is missing; identify the exact missing dependency.
