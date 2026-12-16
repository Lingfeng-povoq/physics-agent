# Native PDF fitting and Level-0 closure

Use [`physics-agent fit`](fit-study.md) for managed real-data fitting, candidate selection and recovery. For individual stages, `physics_agent.tools.pdf_fitting.NativeFit` records commands and artifacts from
NNPDF 4.1.6. It accepts a native YAML runcard from any dataset supported by the
installed NNPDF. `vp-setupfit` creates the native prepared inputs. `n3fit`
trains one replica per stage using the original fast-kernel implementation.
`evolven3fit` reads the trained boundary and applies the theory's EKO archive.
Native `postfit` selects the final members and writes their LHAPDF set.

## Python entry point

```python
from physics_agent.tools.pdf_fitting import NativeFit

run = NativeFit.create("runs/fit-attempt-1", "my-fit.yml", "dis_fit")
run.prepare()
for replica in (1, 2):
    run.train(replica)
run.evolve([1, 2])
run.postfit(minimum=1, chi2_nsigma=4., arclength_nsigma=4., integrability=.5)
run.analyse(["python", "/absolute/path/check_fit.py", str(run.output)],
            ["analysis/summary.json"])
```

Use a new run directory with an existing parent. Configure the native environment
and local resources before launching. The tested environment uses NNPDF 4.1.6,
TensorFlow CPU, LHAPDF and EKO. Set `NNPDF_PROFILE_PATH` and `LHAPDF_DATA_PATH`
when using local caches. The 4.1.6 profile key is `ekos_path`.
Prestage the matching EKO archive. In this release `vp-setupfit --no-net`
can still attempt to retrieve a missing EKO. Native options govern resources
named in the runcard. Paths to resources in the runcard should be absolute
when their meaning depends on the current working directory.

The adapter runs the logged command from the run root, with native output
under the fit name. The `launcher(argv, *, cwd, env, log)` callback can apply
site memory, timeout and worker limits and return the child exit status.
The sample [stage runner](../examples/run-native-fit.py) shows how to call an
external bounded worker. One process at a time can write a run. Each stage
records its status, output paths and first error. `NativeFit(path, ...)` opens
the existing run for later stages. Use a new attempt directory for a failed
training or a changed runcard. For an analysis-only retry, use a new output
path and `attempt=2`. The original attempt remains in place.

Native `save` writes model weights and the preprocessing parameters. In 4.1.6,
`load` and `load_weights_from_fit` can initialise a model from saved weights.
This is a new native optimization invocation. The stage record does not
restore optimizer, callback, stopping or replica-generation state. No native
training checkpoint is used by this adapter.

## Real-data fit iteration

The [two-round HERA DIS example](pdf-fit-iteration.md) uses this runner for real experimental data, records the native next-fit runcard, and separates each round's fitting covariance from one common evaluation covariance.

## External theory covariance

The [matched SLAC study](pdf-theory-covariance.md) uses a local user matrix and records the actual fitting and sampling covariances separately. Use its audit path for the enabled theory-covariance arm.

## Level-0 evidence

The [HERA case](../examples/level0-hera) uses one combined HERA (e^-p)
neutral-current DIS dataset. The YAML and study JSON freeze the no-noise
closure flags, theory, network, seeds, point fraction, vetoes and gates.
The executable case stages are the thin runner, [validphys validation](../examples/analyse-level0-fit.py),
[fit-boundary evolution cross-check](../examples/check-fit-evolution.py)
and [independent evidence verifier](../examples/verify-level0-evidence.py).

The analysis reloads the training weights with the native model builder,
recalculates FK observables and compares them with the final LHAPDF grids.
It aligns the stored t₀ covariance to original measurement IDs. For train
and validation, each χ² uses the appropriate principal submatrix. The
full-set score uses all correlations. Each value is divided by the number
of points in its calculation. Pure data scores, positivity and integrability
are saved separately. The final recovery gate applies only to trained
members accepted by the declared native veto, and scores for the other
trained members are retained. The standalone verifier reads CSV and NumPy
files and does not need NNPDF or LHAPDF.

Shared or combined data covariance, diagonalized mode splitting and model
architectures with a learned (x) transformation require a matching analysis.
The native fit adapter leaves those choices in the runcard. With two
initializations of a small single-channel closure, variation between models
is an optimization diagnostic. Agreement in this single DIS channel constrains
the measured flavour combinations. Individual flavours can remain degenerate.
