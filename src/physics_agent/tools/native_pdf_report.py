"""Table and presentation providers for a native validphys PDF report."""

import numpy as np
import pandas as pd
from reportengine.figure import figure, figuregen
from reportengine.table import table
from validphys.checks import check_pdf_normalize_to
from validphys.pdfgrids import xgrid, xplotting_grid
from validphys.pdfplots import BandPDFPlotter, plot_lumi1d, plot_lumi2d


def _members(coordinates, values):
    index = pd.MultiIndex.from_product(coordinates.values(), names=coordinates.keys())
    return pd.DataFrame(
        values.reshape(len(values), len(index)).T,
        index=index,
        columns=[f"member_{i}" for i in range(len(values))],
    )


def _curves(pdfs, grids):
    return pd.concat(
        {
            pdf.name: _members({"flavour": grid.flavours, "x": grid.xgrid}, grid.grid_values.data)
            for pdf, grid in zip(pdfs, grids, strict=True)
        },
        names=["pdf"],
    )


def _summary(coordinates, stats):
    index = pd.MultiIndex.from_product(coordinates.values(), names=coordinates.keys())
    cv = stats.central_value()
    low, high = stats.errorbar68()
    indices = np.linspace(0, cv.shape[-1] - 1, min(3, cv.shape[-1]), dtype=int)
    rows = np.arange(cv.size).reshape(cv.shape)[..., indices].ravel()
    return pd.DataFrame(
        {"member_0": cv.ravel()[rows], "std": stats.std_error().ravel()[rows],
         "lower68": low.ravel()[rows], "upper68": high.ravel()[rows]},
        index=index[rows],
    )


def _curve_summary(pdfs, grids):
    return pd.concat(
        {
            pdf.name: _summary({"flavour": grid.flavours, "x": grid.xgrid}, grid.grid_values)
            for pdf, grid in zip(pdfs, grids, strict=True)
        },
        names=["pdf"],
    )


@table
def pdf_members(pdfs, xplotting_grids):
    """Unmodified native x-plotting grids with the complete member axis."""
    return _curves(pdfs, xplotting_grids)


@table
def pdf_summary(pdfs, xplotting_grids):
    """Selected points of the native PDF centre, spread and interval."""
    return _curve_summary(pdfs, xplotting_grids)


@table
@check_pdf_normalize_to
def normalized_pdf_members(pdfs, xplotting_grids, normalize_to: (int, str)):
    """The member arrays divided by the same fixed member 0 as the native plot."""
    plotter = BandPDFPlotter(pdfs, xplotting_grids, None, normalize_to, None, None)
    return _curves(pdfs, plotter.xplotting_grids)


@table
def pdf_distance_values(pdfs, distance_grids, variance_distance_grids):
    """Native central and variance distance curves on their common point axis."""
    def column(grids):
        return pd.concat(
            {
                pdf.name: _members({"flavour": grid.flavours, "x": grid.xgrid},
                                   grid.grid_values.data.reshape(1, -1)).iloc[:, 0]
                for pdf, grid in zip(pdfs, grids, strict=True)
            },
            names=["pdf"],
        )

    central = column(distance_grids)
    variance = column(variance_distance_grids)
    return pd.DataFrame({"central_distance": central, "variance_distance": variance})


def strange_fraction_grids(pdfs, Q: (int, float), rs_xmin=0.001, rs_xmax=0.2,
                           rs_npoints=120, rs_denominator_atol=1e-8,
                           rs_denominator_rtol=1e-3):
    """Native Rs basis, with whole-point masking when the full ensemble is unsafe."""
    if not all(np.isfinite(t) and t >= 0 for t in (rs_denominator_atol, rs_denominator_rtol)):
        raise ValueError("Rs denominator tolerances must be finite and nonnegative")
    sample = xgrid(rs_xmin, rs_xmax, npoints=rs_npoints)
    grids, denominators = [], []
    for pdf in pdfs:
        sea = xplotting_grid(pdf, Q, sample, basis="flavour", flavours=[-2, -1])
        ubar, dbar = sea.grid_values.data.transpose(1, 0, 2)
        denominator = ubar + dbar
        threshold = rs_denominator_atol + rs_denominator_rtol * np.max(abs(denominator), axis=0)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            grid = xplotting_grid(pdf, Q, sample, basis="strange_fraction")
        ratios = grid.grid_values.data
        valid = (np.all(np.isfinite(denominator) & (denominator > threshold), axis=0)
                 & np.all(np.isfinite(ratios[:, 0, :]), axis=0))
        grids.append(grid.copy_grid(pdf.stats_class(np.where(valid, ratios, np.nan))))
        denominators.append(denominator)
    return grids, denominators


@figuregen
def plot_strange_fraction(pdfs, strange_fraction_grids, show_mc_errors=True):
    """Native band plot for the dimensionless guarded strange-sea fraction."""
    grids, _ = strange_fraction_grids
    plotter = BandPDFPlotter(pdfs, grids, None, None, None, None, show_mc_errors=show_mc_errors)
    for fig, name in plotter():
        fig.axes[0].set_ylabel(r"$R_s(x,Q)$")
        yield fig, name


@table
def strange_fraction_summary(pdfs, strange_fraction_grids):
    grids, _ = strange_fraction_grids
    return _curve_summary(pdfs, grids)


@table
def strange_fraction_members(pdfs, strange_fraction_grids):
    """Ratio and light-sea denominator on the same member and x axes."""
    grids, denominators = strange_fraction_grids
    ratios = _curves(pdfs, grids)
    operands = pd.concat(
        {
            pdf.name: _members({"flavour": grid.flavours, "x": grid.xgrid}, denominator)
            for pdf, grid, denominator in zip(pdfs, grids, denominators, strict=True)
        },
        names=["pdf"],
    )
    return pd.concat({"ratio": ratios, "denominator_xf": operands}, names=["quantity"])


@table
def luminosity_members(pdfs, pdfs_lumis):
    return pd.concat(
        {pdf.name: _members({"mass_GeV": grid.m}, grid.grid_values.data)
         for pdf, grid in zip(pdfs, pdfs_lumis, strict=True)},
        names=["pdf"],
    )


@table
def luminosity_summary(pdfs, pdfs_lumis):
    return pd.concat(
        {pdf.name: _summary({"mass_GeV": grid.m}, grid.grid_values)
         for pdf, grid in zip(pdfs, pdfs_lumis, strict=True)},
        names=["pdf"],
    )


@table
def luminosity_surface_members(pdf, lumigrid2d):
    data = _members({"mass_GeV": lumigrid2d.m, "y": lumigrid2d.y}, lumigrid2d.grid_values.data)
    return pd.concat({pdf.name: data}, names=["pdf"])


@figure
def plot_mass_rapidity_luminosity(pdf, lumi_channel, lumigrid2d, sqrts: (float, int)):
    """Native surface plot with the units of the stored kernel."""
    fig = plot_lumi2d(pdf, lumi_channel, lumigrid2d, sqrts)
    fig.axes[-1].set_ylabel(r"$\mathrm{d}^2\mathcal{L}/(\mathrm{d}M^2\,\mathrm{d}y)$ (GeV$^{-2}$)")
    return fig


@figure
def plot_mass_luminosity(pdfs, pdfs_lumis, lumi_channel, sqrts: (float, int),
                         y_cut=None, scale="log", lumi_yscale="linear", show_mc_errors=True):
    """Native 1D luminosity plot with a log-y option for positive bands."""
    if lumi_yscale not in ("linear", "log"):
        raise ValueError("Use lumi_yscale 'linear' or 'log'")
    fig = plot_lumi1d(pdfs, pdfs_lumis, lumi_channel, sqrts, y_cut=y_cut, scale=scale,
                      show_mc_errors=show_mc_errors)
    if lumi_yscale == "log":
        bands = []
        for grid in pdfs_lumis:
            stats = grid.grid_values
            bands.extend((stats.central_value(), *stats.errorbar68()))
            if show_mc_errors:
                bands.extend(stats.errorbarstd())
        values = np.asarray(bands)
        if not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError("Log luminosity scale needs positive finite plotted bands")
        ax = fig.axes[0]
        ax.set_yscale("log")
        ax.set_ylim(values.min() / 1.2, values.max() * 1.2)
    return fig


def report_style(output_path):
    """Provide a local stylesheet without legacy reportengine site assets."""
    name = "report.css"
    (output_path / name).write_text(
        """
body {
    margin: 0;
    color: #182630;
    background: #fff;
    font: 1rem/1.55 system-ui, sans-serif;
}
.container { max-width: 76rem; margin: auto; padding: 0.8rem 1rem; }
.masthead { border-bottom: 1px solid #ccd6dc; font-size: 1.25rem; font-weight: 650; }
.docs-layout { display: grid; grid-template-columns: 14rem minmax(0, 1fr); gap: 1.5rem; }
.menu ul { padding-left: 1.1rem; }
a { color: #154a72; }
figure { margin: 0.75rem 0 1rem; }
figure img { display: block; max-width: 100%; height: auto; }
figcaption, .site-footer { font-size: 0.9rem; }
.figiterwrapper { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; margin-bottom: 1rem; }
td, th { padding: 0.3rem 0.5rem; border-bottom: 1px solid #ccd6dc; }
@media (max-width: 56rem) { .docs-layout, .figiterwrapper { display: block; } }
""",
        encoding="utf-8",
    )
    return name
