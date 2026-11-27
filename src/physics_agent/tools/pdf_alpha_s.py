"""Native uncertainty for ordinary MC PDFs with one appended alpha_s pair."""

from collections.abc import Mapping
from importlib import import_module
import math
import re

from .lhapdf_derived import _GridFile, _native_set_sources, _set_file
from .lhapdf_members import native_value
from .pdf_derived import _finite
from .pdf_statistics import ONE_SIGMA_CL


class ReplicaAlphaSBundle:
    """Read an exact LHAPDF replicas+as layout and route its complete values."""

    def __init__(self, name):
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_+][A-Za-z0-9_.+-]*", name):
            raise ValueError("Supply a local LHAPDF set name")
        lhapdf = import_module("lhapdf")
        info = _GridFile.read(_set_file(lhapdf, f"{name}/{name}.info"))
        sources = _native_set_sources.__dict__.setdefault("fingerprints", {})
        if name in sources and sources[name] != info.sha256:
            raise ValueError(f"LHAPDF metadata changed for {name}; start a fresh process")
        pdfset = lhapdf.getPDFSet(name)
        sources[name] = info.sha256
        if native_value(pdfset, "errorType") != "replicas+as":
            raise ValueError("Only replicas+as is supported here; choose a matching native prescription")
        n = native_value(pdfset, "size")
        if n < 5:
            raise ValueError("Require member 0, at least two replicas and a low/high alpha_s pair")
        error_info = native_value(pdfset, "errorInfo")
        if native_value(error_info, "qparts") != [[("replicas", n-3)], [("as", 2)]]:
            raise ValueError("Unexpected native replicas+as group layout")

        if pdfset.get_entry("AlphaS_Type") != "ipol":
            raise ValueError("This route requires the native bundle's tabulated alpha_s encoding")
        nominal = float(pdfset.get_entry("AlphaS_MZ"))
        mz = float(pdfset.get_entry("MZ"))
        if not all(math.isfinite(x) and x > 0 for x in (nominal, mz)):
            raise ValueError("Require finite positive AlphaS_MZ and MZ metadata")
        self.name = name
        self.member_ids = tuple(range(n))
        self.replica_ids = self.member_ids[1:-2]
        self.alpha_s_ids = self.member_ids[-2:]
        roles = ("baseline_central",) + ("pdf_replica",) * (n-3) + ("alpha_s_low", "alpha_s_high")
        grid_paths, members, records = [], [], []
        for i, role in enumerate(roles):
            path = _set_file(lhapdf, f"{name}/{name}_{i:04d}.dat")
            if path.parent.resolve() != info.path.parent.resolve():
                raise ValueError(f"Mixed installations of {name} at member {i}")
            grid = _GridFile.read(path)
            pdf = lhapdf.mkPDF(name, i)
            member_info = pdf.info()
            expected_type = "replica" if role == "pdf_replica" else "central"
            if native_value(pdf, "memberID") != i or native_value(pdf, "type") != expected_type:
                raise ValueError(f"Unexpected member ID or type for {name}/{i}")
            alpha_fields = {k for k in member_info.keys_local() if k.startswith("AlphaS_")}
            is_variation = i in self.alpha_s_ids
            alpha_mz = float(member_info.get_entry("AlphaS_MZ"))
            if is_variation and alpha_fields != {"AlphaS_MZ", "AlphaS_Vals"}:
                raise ValueError(f"Expected only the native alpha_s member overrides for {name}/{i}")
            if not is_variation and (alpha_mz != nominal or alpha_fields):
                raise ValueError(f"Unexpected alpha_s variation in the baseline block at member {i}")
            runtime_mz = pdf.alphasQ(mz)
            if not all(math.isfinite(x) and x > 0 for x in (alpha_mz, runtime_mz)):
                raise ValueError(f"Invalid effective alpha_s at member {i}")
            if i in self.replica_ids and runtime_mz != records[0]["alpha_s_at_MZ_runtime"]:
                raise ValueError(f"Baseline member {i} has different runtime alpha_s")
            grid.check()
            grid_paths.append(path)
            members.append(pdf)
            records.append({"id": i, "role": role, "type": expected_type, "alpha_s_MZ_metadata": alpha_mz,
                            "alpha_s_at_MZ_runtime": runtime_mz, "MZ_GeV": mz, "file": grid.record()})
        if not records[-2]["alpha_s_MZ_metadata"] < nominal < records[-1]["alpha_s_MZ_metadata"]:
            raise ValueError("The appended alpha_s pair must bracket the baseline, low then high")
        low, high = (r["alpha_s_at_MZ_runtime"] for r in records[-2:])
        if not low < records[0]["alpha_s_at_MZ_runtime"] < high:
            raise ValueError("The appended alpha_s pair does not bracket the runtime baseline")
        info.check()
        self.info_file = info.record()
        self.member_paths = tuple(grid_paths)
        self.members = tuple(members)
        self.member_records = tuple(records)
        self._set = pdfset

    def summary(self, member_values: Mapping):
        """Forward an exact member-ID vector to LHAPDF's nominal one-sigma action."""
        if (not isinstance(member_values, Mapping) or any(type(i) is not int for i in member_values)
                or set(member_values) != set(self.member_ids)):
            raise ValueError("Supply exactly the original integer member IDs, including the alpha_s pair")
        values = [_finite(member_values[i], f"observable of member {i}") for i in self.member_ids]
        native = self._set.uncertainty(values, -1, False)
        result = {
            "confidence_level_percent": ONE_SIGMA_CL,
            "replica_ddof": 1,
            "member0": values[0],
            "central": native.central,
            "alpha_s_low_prediction": values[self.alpha_s_ids[0]],
            "alpha_s_high_prediction": values[self.alpha_s_ids[1]],
            "pdf_minus": native.errminus_pdf,
            "pdf_plus": native.errplus_pdf,
            "pdf_symmetric": native.errsymm_pdf,
            "alpha_s_minus": native.errminus_par,
            "alpha_s_plus": native.errplus_par,
            "alpha_s_symmetric": native.errsymm_par,
            "total_minus": native.errminus,
            "total_plus": native.errplus,
            "total_symmetric": native.errsymm,
        }
        if not all(math.isfinite(x) for x in result.values()):
            raise ValueError("Nonfinite LHAPDF uncertainty")
        return result
