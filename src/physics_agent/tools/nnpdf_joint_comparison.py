"""Joint fixed experimental covariance comparisons with native validphys."""

from dataclasses import asdict, dataclass, replace
import hashlib
import json

import numpy as np
import pandas as pd

from .dataset_comparison import ExperimentalData, MemberPredictions, compare_dataset
from .nnpdf import local_loader
from .nnpdf_comparison import (
    _bind_nnpdf_dataset,
    _central_frame,
    _ids,
    _native_member_ids,
    _native_pdf,
    _point_mapping,
    _same_ids,
)


def _label(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Supply a nonempty {field}")
    return value


@dataclass(frozen=True)
class ErrorExclusion:
    """Exclude a native systematic type by exact label or prefix."""

    type_label: str
    reason: str
    prefix: bool = False

    def __post_init__(self):
        _label(self.type_label, "systematic type label")
        _label(self.reason, "exclusion reason")
        if type(self.prefix) is not bool:
            raise ValueError("prefix must be boolean")

    def matches(self, name):
        return name.startswith(self.type_label) if self.prefix else name == self.type_label


@dataclass(frozen=True)
class ExperimentalErrorPolicy:
    """Classify named experimental types and document any exclusions."""

    reason: str
    named_types: tuple[str, ...] = ()
    exclusions: tuple[ErrorExclusion, ...] = ()

    def __post_init__(self):
        _label(self.reason, "experimental error policy reason")
        if isinstance(self.named_types, str):
            raise ValueError("named_types must be a sequence of native type labels")
        names = tuple(_label(name, "named systematic type") for name in self.named_types)
        rules = tuple(self.exclusions)
        if len(names) != len(set(names)):
            raise ValueError("Duplicate named experimental systematic types")
        if any(not isinstance(rule, ErrorExclusion) for rule in rules):
            raise TypeError("Supply ErrorExclusion entries")
        object.__setattr__(self, "named_types", names)
        object.__setattr__(self, "exclusions", rules)


@dataclass(frozen=True)
class RegisteredDataset:
    """One registered dataset variant and its original point selection.

    All descriptions in one comparison share the separately specified theory.
    A null variant explicitly requests the registered default.
    """

    dataset: str
    variant: str | None
    unit: str
    cuts: str
    errors: ExperimentalErrorPolicy
    cfactors: tuple[str, ...] = ()
    point_ids: tuple[int, ...] | None = None
    weight: int = 1
    label: str | None = None


@dataclass(frozen=True)
class JointPoint:
    """Original point within a canonical registered dataset and resolved variant."""

    dataset: str
    variant: str | None
    point_id: int

    def key(self):
        _label(self.dataset, "registered dataset identity")
        if self.variant is not None:
            _label(self.variant, "resolved variant")
        point, = _ids((self.point_id,), "Original joint point")
        return json.dumps([self.dataset, self.variant, point], separators=(",", ":"))


@dataclass(frozen=True)
class FixedT0:
    pdf: str
    member: int

    def __post_init__(self):
        _label(self.pdf, "fixed t0 PDF")
        member, = _ids((self.member,), "Fixed t0 reference member")
        object.__setattr__(self, "member", member)


def _error_view(cd, policy):
    from validphys.covmats import INTRA_DATASET_SYS_NAME

    systypes = cd.systype_table.copy(deep=True)
    sources = []
    seen_names, seen_rules = set(), set()
    for index, row in cd.systype_table.iterrows():
        name = _label(row["name"], "native systematic type")
        treatment = row["treatment"]
        rules = [rule for rule in policy.exclusions if rule.matches(name)]
        if len(rules) > 1 or (rules and name in policy.named_types):
            raise ValueError(f"{cd.setname}: ambiguous policy for systematic type {name}")
        scope = None
        if name == "SKIP":
            reason = "Registered CommonData marks this source SKIP"
        elif rules:
            rule, = rules
            systypes.loc[index, "name"] = "SKIP"
            seen_rules.add(rule)
            reason = rule.reason
        else:
            if name.startswith("THEORY"):
                raise ValueError(f"{cd.setname}: explicitly exclude theory systematic {name} "
                                 "or choose a supported experimental variant")
            if treatment not in ("ADD", "MULT"):
                raise ValueError(f"{cd.setname}: unsupported systematic treatment {treatment!r}")
            if name in INTRA_DATASET_SYS_NAME:
                scope = "uncorrelated" if name == "UNCORR" else "dataset"
            else:
                if name not in policy.named_types:
                    raise ValueError(f"{cd.setname}: classify named systematic {name} "
                                     "as experimental or explicitly exclude it")
                if name in seen_names:
                    raise ValueError(f"{cd.setname}: duplicate named systematic type {name}")
                seen_names.add(name)
                scope = "shared_by_type"
            reason = policy.reason
        sources.append({"native_index": int(index), "type": name, "treatment": treatment,
                        "retained": scope is not None, "correlation_scope": scope, "reason": reason})
    if set(policy.named_types) != seen_names or set(policy.exclusions) != seen_rules:
        raise ValueError(f"{cd.setname}: error policy contains unmatched named types or exclusions")
    return replace(cd, systype_table=systypes), {
        "policy": asdict(policy), "statistical_uncertainty": "retained, point-uncorrelated",
        "systematics": sources,
    }


def _member_frame(bound, pdf, member_ids):
    from validphys.convolution import predictions

    frame = predictions(bound.native, pdf)
    _same_ids(_ids(frame.index, "Native FK prediction IDs"), bound.ids, "Native FK predictions")
    _same_ids(_ids(frame.columns, "Native prediction member IDs"), member_ids, "Native prediction members")
    return frame


def _reference_vectors(bounds, pdf, ensemble, member):
    from validphys.covmats import dataset_t0_predictions

    if member >= ensemble.size:
        raise ValueError("Fixed t0 reference member is outside the native PDF ensemble")
    if member == 0:
        vectors = []
        for bound in bounds:
            frame = _central_frame(bound.native, pdf, bound.ids)
            native_values = dataset_t0_predictions(bound.native, pdf)
            if not np.array_equal(native_values, frame[0].to_numpy()):
                raise ValueError("Native t0 vector differs from the labelled central predictions")
            vectors.append(pd.Series(native_values, index=frame.index).loc[list(bound.ids)].to_numpy())
        return vectors
    member_ids = _native_member_ids(pdf, ensemble)
    return [_member_frame(bound, pdf, member_ids).loc[list(bound.ids), member].to_numpy()
            for bound in bounds]


def _joint_covariance(bounds, views, references):
    from validphys.covmats import (
        INTRA_DATASET_SYS_NAME,
        dataset_inputs_covmat_from_systematics,
        dataset_inputs_t0_covmat_from_systematics,
    )

    shared_frames = []
    central_values = [None] * len(bounds) if references is None else references
    for bound, cd, reference in zip(bounds, views, central_values, strict=True):
        if reference is not None and not np.isfinite(reference).all():
            raise ValueError("Nonfinite fixed t0 reference")
        systematics = cd.systematic_errors(reference)
        entries = tuple(i + 1 for i in bound.ids)
        if (_ids(cd.stat_errors.index, "Statistical uncertainty indices") != entries
                or _ids(systematics.index, "Systematic uncertainty indices") != entries):
            raise ValueError("Native covariance inputs are not aligned with CommonData")
        if not np.isfinite(systematics.to_numpy()).all() or not np.isfinite(cd.stat_errors.to_numpy()).all():
            raise ValueError("Nonfinite native experimental uncertainties")
        special = systematics.loc[:, ~systematics.columns.isin(INTRA_DATASET_SYS_NAME)]
        if not special.columns.is_unique:
            raise ValueError("Duplicate named native covariance columns")
        shared_frames.append(special)
    inputs = [bound.data_input for bound in bounds]
    options = dict(data_input=inputs, use_weights_in_covmat=False, norm_threshold=None)
    if references is None:
        provider = dataset_inputs_covmat_from_systematics
        covariance = provider(views, **options)
    else:
        provider = dataset_inputs_t0_covmat_from_systematics
        covariance = provider(views, dataset_inputs_t0_predictions=references, **options)

    # Save only sources whose type connects at least two registered datasets.
    names = dict.fromkeys(name for frame in shared_frames for name in frame.columns)
    vectors = {
        name: np.concatenate([frame[name].to_numpy() if name in frame else np.zeros(len(frame))
                              for frame in shared_frames]).tolist()
        for name in names if sum(name in frame for frame in shared_frames) > 1
    }
    return covariance, f"{provider.__module__}.{provider.__name__}", vectors


def compare_nnpdf_datasets(datasets, pdfs, *, theoryid, covariance, t0=None, groups=None,
                           replica_ddof=0, confidence_level=None, profile=None):
    """Compare native PDF ensembles against one joint experimental covariance.

    Use one RegisteredDataset per dataset/variant. The declared dataset and
    point order defines the result axes. Marginal groups accept JointPoint
    objects in canonical registered coordinates. The native joint providers
    build one covariance for all independent PDF sets and their members.
    """
    datasets = tuple(datasets)
    if not datasets or any(not isinstance(item, RegisteredDataset) for item in datasets):
        raise ValueError("Supply one or more RegisteredDataset descriptions")
    if covariance not in ("experimental", "t0") or (covariance == "t0") != isinstance(t0, FixedT0):
        raise ValueError("Use experimental covariance or t0 with an explicit FixedT0 PDF and member")
    if t0 is not None and covariance == "experimental":
        raise ValueError("A fixed t0 reference only applies to t0 covariance")
    pdfs = (pdfs,) if isinstance(pdfs, str) else tuple(pdfs)
    if not pdfs or len(set(_label(name, "PDF set name") for name in pdfs)) != len(pdfs):
        raise ValueError("Supply distinct PDF set names")

    bounds, views, dataset_records, points = [], [], [], []
    selections, seen_datasets = {}, set()
    loader = local_loader(profile)
    for item in datasets:
        if isinstance(item.weight, (bool, np.bool_)) or item.weight != 1:
            raise ValueError("Joint comparisons support only dataset weight 1")
        _label(item.dataset, "registered dataset name")
        if item.variant is not None:
            _label(item.variant, "requested variant")
        if not isinstance(item.errors, ExperimentalErrorPolicy):
            raise TypeError("Supply an explicit ExperimentalErrorPolicy for each dataset")
        bound = _bind_nnpdf_dataset(item.dataset, theoryid=theoryid, unit=item.unit,
                                    variant=item.variant, cfactors=item.cfactors, cuts=item.cuts,
                                    select=None, selection_label=None, point_ids=item.point_ids,
                                    loader=loader, preserve_order=True, simple_fk_only=True)
        identity = bound.native.commondata.name, bound.provenance["variant"]
        if identity in seen_datasets:
            raise ValueError(f"Duplicate registered dataset/variant: {identity}")
        seen_datasets.add(identity)
        name = identity[0] if item.label is None else _label(item.label, "dataset group label")
        if name == "all" or name in selections:
            raise ValueError(f"Duplicate or reserved marginal group: {name}")
        ids = [JointPoint(*identity, point).key() for point in bound.ids]
        selections[name] = ids
        points.extend({**mapping, "key": key, "dataset": identity[0], "variant": identity[1],
                       "dataset_group": name, "unit": item.unit}
                      for mapping, key in zip(_point_mapping(bound.kinematics), ids, strict=True))
        view, error_record = _error_view(bound.commondata, item.errors)
        dataset_records.append({**bound.provenance, "registered_dataset": identity[0],
                                "group": name, "weight": 1, "error_sources": error_record})
        bounds.append(bound)
        views.append(view)
    for name, requested in (groups or {}).items():
        if name == "all" or name in selections:
            raise ValueError(f"Duplicate or reserved marginal group: {name}")
        selections[_label(name, "marginal group name")] = [point.key() for point in requested]

    axes = [point["key"] for point in points]
    pdf_inputs, comparisons = {}, {}
    # Bind a reference once and reuse its PDF identity if it is also compared.
    loaded_pdfs = {}
    references = reference_record = None
    if t0 is not None:
        pdf, ensemble, source = loaded_pdfs[t0.pdf] = _native_pdf(t0.pdf)
        references = _reference_vectors(bounds, pdf, ensemble, t0.member)
        reference_record = {**asdict(t0), "ensemble_identity": ensemble.identity, "pdf_input": source,
                            "predictions": np.concatenate(references).tolist()}
    matrix, provider, shared_sources = _joint_covariance(bounds, views, references)
    label = ("experimental covariance, data-centred" if t0 is None else
             f"experimental covariance, fixed t0 from {t0.pdf} member {t0.member}")
    data = np.concatenate([view.central_values.to_numpy() for view in views])
    identity_parts = [record["identity"] for record in dataset_records]
    identity = "nnpdf:joint:sha256:" + hashlib.sha256(json.dumps(identity_parts).encode()).hexdigest()
    experimental = ExperimentalData(identity, axes, data, axes, matrix, label)
    matrix_bytes = np.asarray(experimental.covariance, dtype="<f8", order="C").tobytes()
    covariance_hash = hashlib.sha256(matrix_bytes).hexdigest()

    for name in pdfs:
        pdf, ensemble, source = loaded_pdfs[name] if name in loaded_pdfs else _native_pdf(name)
        member_ids = _native_member_ids(pdf, ensemble)
        frames = [_member_frame(bound, pdf, member_ids) for bound in bounds]
        values = np.vstack([frame.loc[list(bound.ids), list(member_ids)].to_numpy()
                            for bound, frame in zip(bounds, frames, strict=True)])
        prediction = MemberPredictions(identity, ensemble, axes, member_ids, values)
        hessian_cl = confidence_level if ensemble.error_type != "replicas" else None
        result = compare_dataset(experimental, prediction, groups=selections,
                                 replica_ddof=replica_ddof, confidence_level=hessian_cl)
        del result["data"], result["covariance"]
        comparisons[name] = {**result, "covariance_sha256": covariance_hash}
        pdf_inputs[name] = {**source, "native_prediction_axes": [
            {"dataset_group": record["group"], "point_ids": [int(i) for i in frame.index],
             "member_ids": [int(i) for i in frame.columns]}
            for record, frame in zip(dataset_records, frames, strict=True)]}

    return {
        "schema_version": 1, "identity": identity, "theoryid": theoryid,
        "datasets": dataset_records, "point_mapping": points, "point_ids": axes, "data": data.tolist(),
        "covariance": experimental.covariance.tolist(),
        "covariance_provenance": {
            "provider": provider, "mode": covariance, "label": label, "sha256": covariance_hash,
            "hash_encoding": "little-endian float64, row-major", "point_ids_each_axis": axes,
            "point_units_each_axis": [point["unit"] for point in points],
            "element_units": "row point unit times column point unit", "t0_reference": reference_record,
            "shared_source_vectors": shared_sources, "regularization": None,
            "pdf_covariance_included": False, "theory_covariance_included": False,
        },
        "statistics": {"replica_ddof": replica_ddof, "hessian_confidence_level_percent": confidence_level,
                       "chi2_per_point_denominator": "number of selected points",
                       "marginal_covariance": "principal submatrix of the joint covariance",
                       "pdf_member_alignment": "within each PDF only"},
        "pdf_inputs": pdf_inputs, "comparisons": comparisons,
    }
