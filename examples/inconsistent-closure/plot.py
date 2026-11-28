"""Plot two HERA channels and the covariance/whitened-residual diagnosis."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np
from scipy.linalg import cholesky, solve_triangular


def save(fig, directory, name):
    for suffix in ("pdf","png"):
        with (directory/f"{name}.{suffix}").open("xb") as stream:
            fig.savefig(stream,format=suffix,dpi=170)
    plt.close(fig)


def plots(root, study, out):
    with np.load(root/"results"/"control"/"arrays.npz") as p, np.load(root/"results"/"underestimated"/"arrays.npz") as m:
        data=[dict(p),dict(m)]
    base = data[0]
    out.mkdir(parents=True)
    colors = {"control":"#215d85","underestimated":"#a94d2f"}
    labels = {"control":"Correct error model","underestimated":"Underestimated error model"}
    fig, axes = plt.subplots(2,3,figsize=(11.5,7.0),layout="constrained")
    for row, dataset in enumerate(study["datasets"]):
        select = base["dataset"] == dataset
        x,q2,_ = base["kinematics"].T
        available = np.unique(q2[select])
        # Fixed quantiles of the common point axis, independent of predictions.
        slices = available[np.round((len(available)-1)*np.array([.1,.45,.8])).astype(int)]
        for col,slice_q2 in enumerate(slices):
            ax=axes[row,col]
            subset=np.flatnonzero(select & (q2==slice_q2))
            idx=subset[np.argsort(x[subset])]
            ax.plot(x[idx],base["t0"][idx],color="#292929",ls="--",lw=1.3,label="Generating law")
            ax.errorbar(x[idx],base["l1"][idx],yerr=np.sqrt(np.diag(base["covariance_gen"])[idx]),
                        fmt="o",color="#484848",ms=3.0,lw=.7,label="Shared Level 1")
            for arm,record in zip(study["names"],data,strict=True):
                centre=record["postfit_mean"][idx]
                width=record["postfit_sample_stddev"][idx]
                ax.plot(x[idx],centre,color=colors[arm],lw=1.3,label=labels[arm])
                ax.fill_between(x[idx],centre-width,centre+width,color=colors[arm],alpha=.22,lw=0)
            charge="-" if row==0 else "+"
            ax.set(xscale="log",title=rf"$e^{{{charge}}}p$, $Q^2={slice_q2:g}$ GeV$^2$",xlabel=r"$x_{\rm Bj}$")
            ax.xaxis.set_minor_formatter(NullFormatter())
            if np.log10(x[idx[-1]]/x[idx[0]]) < .8:
                ticks = np.unique(x[idx[[0,len(idx)//2,-1]]])
                ax.set_xticks(ticks)
                ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            if col==0:
                ax.set_ylabel(r"$\sigma_{r,\rm NC}$")
            ax.grid(alpha=.15)
    handles, names = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,names,ncols=4,loc="outside lower center",frameon=False,fontsize=9)
    save(fig,out,"data-and-closure")

    fig,(spectrum,residual)=plt.subplots(1,2,figsize=(10.4,4.0),layout="constrained")
    cgen=base["covariance_gen"]
    chol=cholesky(cgen,lower=True)
    ordered=np.arange(1,len(chol)+1)
    spectrum.plot(ordered,np.linalg.eigvalsh(cgen)[::-1],ls="--",color="#292929",label=r"$C_{\rm gen}$")
    residual.plot(ordered,solve_triangular(chol,base["t0"]-base["l1"],lower=True),
                  ls="--",lw=.65,alpha=.6,color="#454545",label="Generating law")
    for arm,record in zip(study["names"],data,strict=True):
        spectrum.plot(ordered,np.linalg.eigvalsh(record["actual_fitting"])[::-1],lw=.95,
                      color=colors[arm],label=labels[arm])
        white=solve_triangular(chol,record["postfit_mean"]-base["l1"],lower=True)
        residual.plot(ordered,white,lw=.65,alpha=.8,color=colors[arm],label=labels[arm])
    residual.axvline(study["expected_counts"][0]+.5,color="#8a8a8a",lw=.8)
    spectrum.set(yscale="log",xlabel="Eigenvalue index",ylabel="Covariance eigenvalue")
    residual.set(xlabel=r"Point position ($e^-p$, then $e^+p$)",ylabel=r"Residual whitened by $C_{\rm gen}$")
    for ax in (spectrum,residual):
        ax.grid(alpha=.15)
        ax.legend(fontsize=8,frameon=False)
    save(fig,out,"covariance-and-residuals")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","study","out"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    plots(args.root,json.loads(args.study.read_text()),args.out)
