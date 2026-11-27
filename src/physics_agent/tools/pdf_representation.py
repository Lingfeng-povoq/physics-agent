"""Thin validphys adapter for one-displacement symmetric Hessian grids."""

from pathlib import Path

import lhapdf
import numpy as np
import pandas as pd
from validphys import hessian2mc, lhaindex, lhio
from validphys.core import PDF

from .lhapdf_members import native_value
from .pdf_statistics import hessian_confidence_scale


def write_symmetric_hessian_to_mc(pdf: PDF, mc_pdf_name: str, num_members: int,
                                  watt_thorne_rnd_seed: int):
    """Lift each symmetric eigenvector to a +/- pair, then use native Watt–Thorne."""
    source = Path(lhaindex.finddir(pdf.name))
    root = Path(lhaindex.get_lha_datapath()).resolve()
    if pdf.error_type != "symmhessian" or len(pdf) < 2:
        raise ValueError("Require an ordinary symmetric Hessian grid")
    if source.resolve() == root / mc_pdf_name or Path(mc_pdf_name).name != mc_pdf_name:
        raise ValueError("Require a distinct local LHAPDF set name")
    if type(num_members) is not int or not 2 <= num_members <= 9999:
        raise ValueError("Require between 2 and 9999 replicas")
    if type(watt_thorne_rnd_seed) is not int or not 0 <= watt_thorne_rnd_seed < 2**32:
        raise ValueError("Require an explicit MT19937 seed")
    dest = root / mc_pdf_name
    dest.mkdir(exist_ok=False)
    cl = native_value(lhapdf.getPDFSet(pdf.name), "errorConfLevel")
    scale = hessian_confidence_scale(cl)
    _, members = lhio.load_all_replicas(pdf)
    reference = lhio.rep_matrix(members)
    central = reference.iloc[:, [0]].to_numpy()
    delta = (reference.iloc[:, 1:].to_numpy() - central) * scale
    n_eig = len(pdf) - 1
    values = np.empty((len(central), 1 + 2 * n_eig))
    values[:, [0]] = central
    # Native indexing treats odd members as negative and even as positive.
    values[:, 1::2] = central - delta
    values[:, 2::2] = central + delta
    paired = pd.DataFrame(values, index=reference.index, columns=range(1, 2 + 2*n_eig))
    del reference, members, delta, central
    draws = np.random.RandomState(watt_thorne_rnd_seed).standard_normal((num_members, n_eig))
    hessian2mc.write_new_lhapdf_info_file_from_previous_pdf(
        source, pdf.name, dest, mc_pdf_name, num_members,
        description_set=f"MC representation of {pdf.name} via symmetric Hessian displacements",
    )
    hessian2mc.write_mc_watt_thorne_replicas(draws, paired, dest)
