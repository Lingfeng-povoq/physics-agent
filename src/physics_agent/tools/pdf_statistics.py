"""Statistics of complete, ordered PDF member predictions.

These functions operate on observables after propagation through each member.
They neither infer independence between sets nor turn a PDF spread into a
standard error on the ensemble mean. Compound error sets require their own
prescription and are deliberately not guessed here.
"""

import math
from statistics import NormalDist, fmean, stdev, pstdev


ONE_SIGMA_CL = 68.26894921370858
ERROR_TYPES = {"replicas", "symmhessian", "hessian"}


def hessian_confidence_scale(native_confidence_level, confidence_level=None):
    """Gaussian confidence-level conversion for ordinary Hessian errors."""
    native_cl = float(native_confidence_level)
    target_cl = ONE_SIGMA_CL if confidence_level is None else float(confidence_level)
    if not 0 < native_cl < 100 or not 0 < target_cl < 100:
        raise ValueError("Hessian confidence levels must lie strictly between 0 and 100")
    normal = NormalDist()
    return normal.inv_cdf((1 + target_cl / 100) / 2) / normal.inv_cdf((1 + native_cl / 100) / 2)


def summarize_members(values, error_type, *, replica_ddof=1,
                      native_confidence_level=None, confidence_level=None):
    """Return central and symmetric/asymmetric errors; values[0] is member 0.

    Replicas use all entries after member 0 and the requested variance
    normalization. Their standard deviation is not a quantile interval.
    Hessian CL conversions use the same Gaussian convention as LHAPDF.
    """
    values = tuple(float(v) for v in values)
    if error_type not in ERROR_TYPES:
        raise ValueError(f"Unsupported error type {error_type!r}; use its native prescription")
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Member predictions must be finite")
    if type(replica_ddof) is not int or replica_ddof not in (0, 1):
        raise ValueError("replica_ddof must be 0 or 1")
    if len(values) < (3 if error_type == "replicas" else 2):
        raise ValueError("Supply member 0 and the complete error ensemble")
    target_cl = ONE_SIGMA_CL if confidence_level is None else float(confidence_level)
    if not math.isfinite(target_cl) or not 0 < target_cl < 100:
        raise ValueError("Confidence level must lie strictly between 0 and 100")

    if error_type == "replicas":
        if not math.isclose(target_cl, ONE_SIGMA_CL, rel_tol=0, abs_tol=1e-6):
            raise ValueError("Replica standard deviations are not arbitrary-CL quantile intervals")
        central = fmean(values[1:])
        symmetric = stdev(values[1:]) if replica_ddof else pstdev(values[1:])
        plus = minus = symmetric
        scale = 1.0
        prescription = f"replica mean and standard deviation (ddof={replica_ddof})"
        native_cl = None
    else:
        native_cl = ONE_SIGMA_CL if native_confidence_level is None else float(native_confidence_level)
        if not math.isfinite(native_cl) or not 0 < native_cl < 100:
            raise ValueError("Hessian native confidence level must lie between 0 and 100")
        scale = hessian_confidence_scale(native_cl, target_cl)
        central = values[0]
        if error_type == "symmhessian":
            symmetric = math.sqrt(math.fsum((v - central) ** 2 for v in values[1:]))
            plus = minus = symmetric
            prescription = "symmetric Hessian displacements from member 0"
        else:
            if (len(values) - 1) % 2:
                raise ValueError("Asymmetric Hessian members must form ordered +/- pairs")
            pairs = tuple(zip(values[1::2], values[2::2]))
            plus = math.sqrt(math.fsum(max(a-central, b-central, 0) ** 2 for a, b in pairs))
            minus = math.sqrt(math.fsum(max(central-a, central-b, 0) ** 2 for a, b in pairs))
            symmetric = 0.5 * math.sqrt(math.fsum((a-b) ** 2 for a, b in pairs))
            prescription = "paired Hessian master formulas; symmetric error uses half differences"
        plus, minus, symmetric = plus * scale, minus * scale, symmetric * scale
    if not all(math.isfinite(v) for v in (central, plus, minus, symmetric)):
        raise ValueError("Non-finite ensemble statistics")
    return {"central": central, "error": symmetric, "error_plus": plus,
            "error_minus": minus, "member0": values[0],
            "member0_minus_central": values[0] - central, "members": len(values),
            "error_type": error_type, "prescription": prescription,
            "replica_ddof": replica_ddof if error_type == "replicas" else None,
            "native_confidence_level": native_cl, "confidence_level": target_cl,
            "confidence_scale": scale}
