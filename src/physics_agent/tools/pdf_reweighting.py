"""One-step Bayesian updating of a complete, initially unweighted replica prior.

No data selection, covariance construction, fitting or grid resampling here.
The caller must establish that the chosen likelihood represents new information.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import math
from statistics import fmean, pstdev

from .pdf_derived import Ensemble, MemberValues


@dataclass(frozen=True, init=False)
class ReplicaPosterior:
    """Weights on the original members 1..N, never on stored central member 0.

    Likelihood must be explicit: gaussian_vector uses the full data-vector
    Gaussian likelihood with fixed covariance; nnpdf_chi uses the NNPDF
    radial-shell prescription. They are different conditioning prescriptions.
    chi2 must be the total quadratic form, not chi2 per point or per dof.
    """

    chi2: MemberValues
    n_data: int
    likelihood: str
    probabilities: tuple[float, ...]
    relative_log_weights: tuple[float | None, ...]

    def __init__(self, chi2, *, n_data, likelihood):
        if not isinstance(chi2, MemberValues) or chi2.ensemble.error_type != "replicas":
            raise ValueError("Require a complete unweighted replica prior")
        if type(n_data) is not int or n_data < 1:
            raise ValueError("n_data must be a positive integer")
        if likelihood not in ("gaussian_vector", "nnpdf_chi"):
            raise ValueError("Choose gaussian_vector or nnpdf_chi explicitly")
        if any(c < 0 for c in chi2.values):
            raise ValueError("Total chi2 must be nonnegative")
        c = chi2.values[1:]
        if likelihood == "gaussian_vector" or n_data == 1:
            minimum = min(c)
            logs = tuple(-0.5 * (v - minimum) for v in c)
        else:
            logs = tuple(((n_data - 1) / 2) * math.log(v) - v / 2 if v else None for v in c)
        finite = tuple(v for v in logs if v is not None)
        if not finite or not all(math.isfinite(v) for v in finite):
            raise ValueError("Likelihood has no positive finite support or exceeded numeric range")
        shift = max(finite)
        relative = tuple(v - shift if v is not None else None for v in logs)
        if any(v is not None and not math.isfinite(v) for v in relative):
            raise ValueError("Relative log weight exceeded numeric range")
        raw = tuple(math.exp(v) if v is not None else 0.0 for v in relative)
        total = math.fsum(raw)
        object.__setattr__(self, "chi2", chi2)
        object.__setattr__(self, "n_data", n_data)
        object.__setattr__(self, "likelihood", likelihood)
        object.__setattr__(self, "relative_log_weights", relative)
        object.__setattr__(self, "probabilities", tuple(v / total for v in raw))

    @classmethod
    def from_dataset_comparison(cls, comparison, *, likelihood, group="all"):
        """Update from one result of compare_dataset, including its JSON form."""
        if not isinstance(comparison, Mapping) or comparison.get("schema_version") != 1:
            raise ValueError("Supply a version 1 fixed-covariance comparison result")
        try:
            ensemble = Ensemble(**comparison["ensemble"])
            axes = tuple(comparison["member_ids"])
            selected = comparison["groups"][group]
            point_ids = tuple(selected["point_ids"])
            retained = set(comparison["point_ids"])
            npoints = selected["npoints"]
            raw_chi2 = selected["chi2_members"]
        except (KeyError, TypeError) as exc:
            raise ValueError("Incomplete comparison metadata or unknown comparison group") from exc
        if axes != tuple(range(ensemble.size)) or any(type(i) is not int for i in axes):
            raise ValueError("Expected the complete canonical comparison member axis")
        if (type(npoints) is not int or not point_ids or npoints != len(point_ids)
                or len(set(point_ids)) != npoints or not set(point_ids) <= retained):
            raise ValueError("Comparison group point count and IDs disagree")
        if not isinstance(raw_chi2, Mapping):
            raise ValueError("Supply member-labelled total chi-squared values")
        values = {}
        for key, value in raw_chi2.items():
            try:
                member = int(key)
            except (TypeError, ValueError) as exc:
                raise ValueError("Invalid chi-squared member ID") from exc
            if (type(key) is not int and key != str(member)) or member in values:
                raise ValueError("Invalid or duplicate chi-squared member ID")
            values[member] = value
        return cls(MemberValues(ensemble, values), n_data=len(point_ids), likelihood=likelihood)

    @property
    def ensemble(self):
        return self.chi2.ensemble

    def diagnostics(self):
        p = self.probabilities
        n = len(p)
        entropy = -math.fsum(v * math.log(v) for v in p if v > 0)
        peak = max(p)
        return {
            "n_prior_replicas": n,
            "entropy_effective_replicas": math.exp(entropy),
            "kish_effective_replicas": 1 / math.fsum(v*v for v in p),
            "max_probability": peak,
            "max_probability_members": [i for i, v in enumerate(p, 1) if v == peak],
            "exact_zero_likelihood_members": [i for i, v in enumerate(self.relative_log_weights, 1) if v is None],
            "underflow_zero_weight_members": [i for i, (v, w) in enumerate(zip(self.relative_log_weights, p), 1)
                                              if v is not None and w == 0],
        }

    def _replicas(self, observable):
        if not isinstance(observable, MemberValues) or observable.ensemble != self.ensemble:
            raise ValueError("Observable must have the same verified prior ensemble")
        return observable.values[1:]

    def _mean(self, values):
        return math.fsum(p*v for p, v in zip(self.probabilities, values))

    def summarize(self, observable):
        """Empirical prior and posterior population moments, not SEM or refit."""
        values = self._replicas(observable)
        mean = self._mean(values)
        variance = math.fsum(p*(v-mean)**2 for p, v in zip(self.probabilities, values) if p)
        return {
            "prior_member0": observable.values[0], "prior_mean": fmean(values),
            "prior_std_ddof0": pstdev(values), "posterior_mean": mean,
            "posterior_std": math.sqrt(variance),
            "prescription": "weighted empirical population; member 0 excluded",
        }

    def covariance(self, first, second):
        a, b = self._replicas(first), self._replicas(second)
        ma, mb = self._mean(a), self._mean(b)
        return math.fsum(p*(x-ma)*(y-mb) for p, x, y in zip(self.probabilities, a, b) if p)

    def quantiles(self, observable, probabilities=(0.16, 0.5, 0.84)):
        """Inverse weighted empirical CDF, no interpolation, positive-weight support."""
        values = self._replicas(observable)
        ordered = sorted((v, p) for v, p in zip(values, self.probabilities) if p > 0)
        result = {}
        for q in probabilities:
            if isinstance(q, bool) or not 0 <= q <= 1:
                raise ValueError("Quantile probabilities must be in [0, 1]")
            if q == 0 or q == 1:
                result[q] = ordered[0 if q == 0 else -1][0]
                continue
            cumulative = 0.0
            for v, p in ordered:
                cumulative += p
                if cumulative >= q:
                    break
            result[q] = v
        return result

    def as_dict(self):
        return {
            "schema_version": 1,
            "prior_ensemble": asdict(self.ensemble),
            "n_data": self.n_data, "likelihood": self.likelihood,
            "chi2_members": self.chi2.as_dict(),
            "weights_sum_to_one": dict(enumerate(self.probabilities, 1)),
            "relative_log_weights": dict(enumerate(self.relative_log_weights, 1)),
            "diagnostics": self.diagnostics(),
            "chi2_summary": self.summarize(self.chi2),
        }
