"""Member-resolved comparisons using local validphys datasets and FK providers."""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

from physics_agent.state.records import sha256

from .dataset_comparison import ExperimentalData, MemberPredictions, compare_dataset
from .lhapdf_derived import LHAPDFEnsemble
from .lhapdf_members import native_value
from .nnpdf import local_loader


@dataclass(frozen=True)
class _SelectedCuts:
    """A hashable native cuts object in original zero-based point coordinates."""

    name: str
    ids: tuple[int, ...]

    def load(self):
        return np.array(self.ids, dtype=int)


@dataclass(frozen=True, eq=False)
class PreparedDataset:
    """Fixed data, selected middle kinematics and the bound native dataset."""

    experimental: ExperimentalData
    _kinematics: pd.DataFrame
    native_dataset: object
    _provenance: dict

    @property
    def kinematics(self):
        return self._kinematics.copy(deep=True)

    @property
    def provenance(self):
        return deepcopy(self._provenance)


def _ids(labels, description):
    labels = tuple(labels)
    if not labels or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral) for i in labels):
        raise ValueError(f"{description} must contain integer point or member IDs")
    values = tuple(int(n) for n in labels)
    if len(set(values)) != len(values) or any(n < 0 for n in values):
        raise ValueError(f"{description} requires unique nonnegative IDs")
    return values


def _same_ids(actual, expected, description):
    if set(actual) != set(expected):
        raise ValueError(f"{description} IDs differ from the bound native IDs")


def _file(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def _paths(value):
    if isinstance(value, (str, Path)):
        yield value
    elif value is not None:
        for item in value:
            yield from _paths(item)


def _native_pdf(name):
    from validphys.core import PDF

    bound = LHAPDFEnsemble(name, positivity="native")
    pdf = PDF(name)
    provenance = bound.provenance
    if (pdf.infopath.resolve() != Path(provenance["set_file"]["path"])
            or pdf.error_type != bound.ensemble.error_type or pdf.get_members() != bound.ensemble.size):
        raise ValueError(f"LHAPDF and validphys ensemble metadata disagree for {name}")
    return pdf, bound.ensemble, provenance


def _central_reference(dataset, name, ids):
    pdf, ensemble, provenance = _native_pdf(name)
    vector = _central_frame(dataset, pdf, ids).loc[list(ids), 0].to_numpy(dtype=float)
    return vector, {"name": name, "member": 0, "ensemble_identity": ensemble.identity,
                    "point_ids": list(ids), "predictions": vector.tolist(), "pdf": provenance}


def _central_frame(dataset, pdf, ids):
    from validphys.convolution import central_predictions

    if native_value(pdf.load_t0().central_member, "memberID") != 0:
        raise ValueError("Native fixed covariance reference did not load member 0")
    frame = central_predictions(dataset, pdf)
    _same_ids(_ids(frame.index, "t0 prediction point IDs"), ids, "t0 predictions")
    if _ids(frame.columns, "t0 prediction members") != (0,):
        raise ValueError("Expected exactly native member 0 for the t0 reference")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Nonfinite fixed t0 reference")
    return frame


def _fk_record(dataset, ids, all_ids):
    from validphys.fkparser import load_fktable

    tables = []
    for i, spec in enumerate(dataset.fkspecs):
        full = load_fktable(spec)
        used = spec.load_with_cuts(dataset.cuts)
        original = _ids(full.sigma.index.unique(level=0), "Original FK rows")
        retained = _ids(used.sigma.index.unique(level=0), "Retained FK rows")
        if full.protected:
            if dataset.op != "RATIO" or i != len(dataset.fkspecs) - 1 or len(retained) != 1:
                raise ValueError("Unexpected protected FK operand")
        else:
            if not set(original) <= set(all_ids):
                raise ValueError("FK rows fall outside the original CommonData coordinates")
            _same_ids(retained, ids, "Cut FK rows")
        # Native PineAPPL carries TheoryMeta and binds a theory through its
        # registered path, while the legacy table may give an explicit ID.
        header_theory = (full.metadata.get("TheoryInfo") or {}).get("ID") if spec.legacy else None
        if header_theory is not None and int(header_theory) != dataset.thspec.id:
            raise ValueError("FK header theory ID differs from the selected theory")
        tables.append({
            "header_theory_id": None if header_theory is None else int(header_theory),
            "fk_files": [_file(p) for p in _paths(spec.fkpath)],
            "correction_files": [_file(p) for p in _paths(spec.cfactors)],
            "original_point_ids": list(original), "retained_point_ids": list(retained),
            "hadronic": bool(full.hadronic), "protected_ratio_denominator": bool(full.protected),
            "Q0_GeV": float(full.Q0),
            "x_grid_min": float(np.min(full.xgrid)), "x_grid_max": float(np.max(full.xgrid)),
        })
    return tables


@dataclass(frozen=True, eq=False)
class _BoundDataset:
    native: object
    data_input: object
    commondata: object
    kinematics: pd.DataFrame
    provenance: dict

    @property
    def ids(self):
        return tuple(self.provenance["cuts"]["selected_ids"])


def _bind_nnpdf_dataset(dataset, *, theoryid, unit, variant, cfactors, cuts, select,
                        selection_label, point_ids, loader, preserve_order=False,
                        simple_fk_only=False):
    from nnpdf_data import __version__ as nnpdf_data_version
    from validphys import __version__ as validphys_version
    from validphys import cuts as cuts_module
    from validphys.core import DataSetInput, DataSetSpec

    if type(theoryid) is not int or theoryid <= 0:
        raise ValueError("Supply a positive integer theory ID")
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("Declare the shared native data and prediction unit")
    if cuts not in ("internal", "nocuts"):
        raise ValueError("Choose native 'internal' cuts or explicit 'nocuts'")
    if (select is not None) != (isinstance(selection_label, str) and bool(selection_label.strip())):
        raise ValueError("Supply both select and a nonempty selection_label for a kinematic cut")
    if isinstance(cfactors, str):
        raise ValueError("Supply correction names as a sequence")
    corrections = tuple(cfactors)
    if any(not isinstance(c, str) or not c.strip() for c in corrections) or len(set(corrections)) != len(corrections):
        raise ValueError("Correction names must be unique nonempty strings")

    base = loader.check_dataset(dataset, theoryid=theoryid, cfac=corrections, variant=variant, cuts=cuts)
    meta = base.commondata.metadata
    if variant is not None:
        declared = variant if isinstance(variant, str) else "_".join(variant)
        if meta.applied_variant != declared:
            raise ValueError(f"Resolved variant {meta.applied_variant!r} differs from {declared!r}")
    description = base.thspec.get_description()
    if base.thspec.id != theoryid or int(description["ID"]) != theoryid:
        raise ValueError("Loaded theory ID differs from the request")

    original = base.commondata.load()
    full_common_ids = _ids(original.central_values.index, "Original CommonData indices")
    if full_common_ids != tuple(range(1, original.ndata + 1)) or int(meta.ndata) != original.ndata:
        raise ValueError("Original CommonData must identify all entries using native one-based indices")
    raw_kine = meta.load_kinematics(fill_to_three=False)
    kine = raw_kine.xs("mid", axis=1, level=1).copy()
    if _ids(kine.index, "Kinematic indices") != full_common_ids or not kine.columns.is_unique:
        raise ValueError("CommonData and kinematic entry labels disagree")
    # CommonData keeps three storage columns, including placeholders. The
    # registered kinematic coverage names the physical columns it actually used.
    coverage = list(meta.kinematic_coverage)
    physical = [axis for axis in coverage if axis in kine.columns]
    if (not physical or any(axis not in kine.columns and not axis.startswith("extra_") for axis in coverage)
            or not np.array_equal(kine[physical].to_numpy(),
                                  original.kinematics.to_numpy()[:, [coverage.index(axis) for axis in physical]])):
        raise ValueError("File kinematics and loaded CommonData kinematics disagree")
    all_ids = tuple(i - 1 for i in full_common_ids)
    kine.index = pd.Index(all_ids, name="point_id")
    native_ids = _ids(base.cuts.load() if base.cuts is not None else all_ids, "Native cuts")
    if not set(native_ids) <= set(all_ids):
        raise ValueError("Native cuts refer to unknown CommonData points")
    kept = kine.loc[list(native_ids)]
    if select is not None:
        selector_input = kept.copy(deep=True)
        mask = select(selector_input)
        if isinstance(mask, pd.Series) and not mask.index.equals(kept.index):
            raise ValueError("Custom selection mask is not aligned with original point IDs")
        mask = np.asarray(mask)
        if mask.shape != (len(kept),) or mask.dtype.kind != "b":
            raise ValueError("Custom selection must provide one boolean per native retained point")
        kept = kept.loc[mask]
    explicit_ids = None if point_ids is None else _ids(point_ids, "Requested subset")
    if explicit_ids is not None:
        if not set(explicit_ids) <= set(kept.index):
            raise ValueError("A requested point is outside the retained selection")
        kept = kept.loc[list(explicit_ids)]
    if not preserve_order:
        kept = kept.sort_index()
    ids = _ids(kept.index, "Final cuts")
    spec = DataSetSpec(name=base.name, commondata=base.commondata, fkspecs=base.fkspecs,
                       thspec=base.thspec, cuts=_SelectedCuts(base.name, ids), op=base.op, weight=1)
    if simple_fk_only:
        if spec.op != "NULL" or len(spec.fkspecs) != 1 or len(tuple(_paths(spec.fkspecs[0].fkpath))) != 1:
            raise ValueError("Joint comparisons require one native FK per dataset; compound FK is unsupported")
    cd = spec.load_commondata()
    entries = tuple(i + 1 for i in ids)
    if _ids(cd.central_values.index, "Cut CommonData indices") != entries:
        raise ValueError("Cut CommonData and requested point order disagree")
    inputs = DataSetInput(name=spec.name, cfac=corrections, frac=1, weight=1,
                          custom_group=None, variant=variant)
    fk_tables = _fk_record(spec, ids, all_ids)

    source = meta._parent
    dataset_files = [_file(path) for path in (
        source.metadata_file, meta.path_data_central, meta.path_kinematics,
        *(source.folder / path for path in (meta.data_uncertainties or ())),
    )]
    identity_fields = {
        "dataset": base.name, "variant": meta.applied_variant, "unit": unit,
        "point_ids": list(ids), "data_file_hashes": [p["sha256"] for p in dataset_files],
    }
    digest = hashlib.sha256(json.dumps(identity_fields, sort_keys=True).encode()).hexdigest()
    compound = base.thspec.path / "compound"
    legacy_compounds = [compound / f"FK_{n}-COMPOUND.dat" for n in (base.commondata.legacy_names or ())]
    cut_file_dir = Path(cuts_module.__file__).parent
    provenance = {
        "identity": f"nnpdf:sha256:{digest}", "dataset": base.name, "variant_requested": variant,
        "variant": meta.applied_variant, "data_unit": unit, "theory_unit": unit,
        "covariance_units": f"({unit})^2", "units_source": "caller declaration of matching native units",
        "registered_observable_units": meta.observable.get("units"),
        "registered_plot_y_label": getattr(meta.plotting, "y_label", None),
        "legacy_names": base.commondata.legacy_names, "dataset_files": dataset_files,
        "theoryid": theoryid, "theory": description,
        "theory_card": _file(base.thspec.dbpath / f"{theoryid}.yaml"),
        "cfactors": list(corrections), "fk_operation": base.op, "fk_tables": fk_tables,
        "legacy_compound_files": [_file(path) for path in legacy_compounds if path.is_file()],
        "cuts": {"native_policy": cuts, "native_ids": list(native_ids), "selected_ids": list(ids),
                 "selection_label": selection_label, "explicit_subset_ids": explicit_ids,
                 "original_count": len(all_ids),
                 "default_rules_files": [_file(cut_file_dir / name) for name in ("defaults.yaml", "filters.yaml")]
                 if cuts == "internal" else []},
        "kinematic_variables": list(kine.columns),
        "validphys_version": validphys_version, "nnpdf_data_version": nnpdf_data_version,
    }
    return _BoundDataset(spec, inputs, cd, kept, provenance)


def prepare_nnpdf_dataset(dataset, *, theoryid, unit, variant=None, cfactors=(), cuts="internal",
                          select=None, selection_label=None, point_ids=None,
                          covariance="experimental", t0_pdf=None, profile=None):
    """Bind a local registered dataset, selected points and one fixed covariance.

    `select`, when supplied, accepts the original middle kinematics on the
    native-cut subset and returns a boolean mask. Explicit point IDs further
    restrict this selection in original zero-based coordinates.
    """
    from validphys.covmats import covmat_from_systematics, t0_covmat_from_systematics

    if covariance not in ("experimental", "t0") or (covariance == "t0") != (t0_pdf is not None):
        raise ValueError("Choose experimental covariance or t0 with one explicit reference PDF")
    bound = _bind_nnpdf_dataset(dataset, theoryid=theoryid, unit=unit, variant=variant,
                                cfactors=cfactors, cuts=cuts, select=select,
                                selection_label=selection_label, point_ids=point_ids,
                                loader=local_loader(profile))
    spec, inputs, cd, ids = bound.native, bound.data_input, bound.commondata, bound.ids
    entries = tuple(i + 1 for i in ids)
    systypes = set(cd.systype_table["name"])
    if systypes.intersection({"THEORYCORR", "THEORYUNCORR"}):
        raise ValueError("Registered systematics include theory uncertainties. An experimental-only covariance needs an explicit supported data variant.")
    systematics = cd.systematic_errors()
    if (_ids(cd.stat_errors.index, "Statistical uncertainty indices") != entries
            or _ids(systematics.index, "Systematic uncertainty indices") != entries):
        raise ValueError("Covariance provider inputs are not aligned with CommonData")
    reference = None
    cov_kwargs = {"use_weights_in_covmat": False, "norm_threshold": None}
    if covariance == "experimental":
        cov = covmat_from_systematics(cd, inputs, **cov_kwargs)
        provider = "validphys.covmats.covmat_from_systematics"
        label = "experimental covariance, data-centred"
    else:
        t0, reference = _central_reference(spec, t0_pdf, ids)
        cov = t0_covmat_from_systematics(cd, dataset_input=inputs, dataset_t0_predictions=t0, **cov_kwargs)
        provider = "validphys.covmats.t0_covmat_from_systematics"
        label = f"experimental covariance, fixed t0 from {t0_pdf} member 0"

    provenance = bound.provenance
    provenance["covariance"] = {
        "provider": provider, "point_ids_each_axis": list(ids), "label": label,
        "multiplicative_reference": "experimental central values" if reference is None else "fixed t0",
        "t0_reference": reference, "dataset_weight": 1, "regularization": None,
        "pdf_covariance_included": False, "theory_covariance_included": False,
    }
    experimental = ExperimentalData(provenance["identity"], ids, cd.central_values.to_numpy(),
                                    ids, cov, label)
    return PreparedDataset(experimental, bound.kinematics, spec, provenance)


def _native_member_ids(pdf, ensemble):
    ids = _ids([native_value(p, "memberID") for p in pdf.load().members], "Loaded PDF member IDs")
    if ids != tuple(range(ensemble.size)):
        raise ValueError("Native validphys member load order disagrees with LHAPDF metadata")
    return ids


def _point_mapping(kinematics):
    return [{"point_id": int(point), "commondata_entry": int(point) + 1,
             "kinematics": {k: None if pd.isna(v) else float(v) for k, v in row.items()}}
            for point, row in kinematics.iterrows()]


def compare_nnpdf_dataset(prepared, pdfs, *, groups=None, replica_ddof=0, confidence_level=None):
    """Convolve and compare each complete PDF ensemble against the fixed dataset."""
    from validphys.convolution import predictions

    if not isinstance(prepared, PreparedDataset):
        raise TypeError("Supply a PreparedDataset")
    pdfs = (pdfs,) if isinstance(pdfs, str) else tuple(pdfs)
    if not pdfs or len(set(pdfs)) != len(pdfs):
        raise ValueError("Supply distinct PDF set names")
    comparisons, provenance = {}, {}
    for name in pdfs:
        pdf, ensemble, source = _native_pdf(name)
        _native_member_ids(pdf, ensemble)
        frame = predictions(prepared.native_dataset, pdf)
        pred = MemberPredictions(prepared.experimental.identity, ensemble,
                                 _ids(frame.index, "Native FK prediction IDs"),
                                 _ids(frame.columns, "Native prediction member IDs"), frame.to_numpy())
        hessian_cl = confidence_level if ensemble.error_type != "replicas" else None
        result = compare_dataset(prepared.experimental, pred, groups=groups, replica_ddof=replica_ddof,
                                 confidence_level=hessian_cl)
        provenance[name] = {**source, "native_prediction_point_ids": [int(i) for i in frame.index],
                            "native_prediction_member_ids": [int(i) for i in frame.columns]}
        comparisons[name] = result
    return {"schema_version": 1, "dataset": prepared.provenance,
            "point_mapping": _point_mapping(prepared.kinematics),
            "pdf_inputs": provenance, "comparisons": comparisons}
