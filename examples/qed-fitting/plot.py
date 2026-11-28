"""Export PDF and PNG figures for the verified QED study."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np


def save(fig,out,name):
    for suffix in ("pdf","png"):
        with (out/f"{name}.{suffix}").open("xb") as stream:
            fig.savefig(stream,format=suffix,dpi=170)
    plt.close(fig)


def figures(root,out):
    out.mkdir(parents=True)
    with np.load(root/"results/publication/figure-photons.npz") as f:
        x=f["x"]
        q=f["q_GeV"]
        xf=f["xgamma"]
    rows=json.loads((root/"results/publication/moments.json").read_text())
    fig,(ax,mom)=plt.subplots(1,2,figsize=(10.3,4.0),layout="constrained")
    scale_colors=("#234f82","#008776","#af642b","#9b4661")
    for i,(scale,color) in enumerate(zip(q,scale_colors,strict=True)):
        mean=xf[0,i]
        width=xf[1:,i].std(axis=0,ddof=1)
        ax.plot(x,mean,color=color,label=f"{scale:g} GeV")
        ax.fill_between(x,mean-width,mean+width,color=color,alpha=.17,lw=0)
    for member in dict.fromkeys(row["member"] for row in rows):
        take=[row for row in rows if row["member"]==member]
        central=member=="published_0"
        label="Published member 0" if central else member.replace("training_","Training member ")
        mom.plot([r["Q_GeV"] for r in take],[100*r["photon"]["in_grid"] for r in take],
                 lw=1.9 if central else .85,ls="-" if central else "--",marker="o",ms=3.4,label=label)
    ax.set(xscale="log",xlabel="x",ylabel=r"$x\gamma(x,Q)$")
    mom.set(xscale="log",xlabel=r"$Q$ [GeV]",ylabel="Photon momentum fraction [%]")
    ax.legend(fontsize=8,frameon=False)
    mom.legend(fontsize=8,frameon=False)
    for a in (ax,mom):
        a.xaxis.set_minor_formatter(NullFormatter())
        a.grid(alpha=.18)
    save(fig,out,"photon-and-momentum")

    with np.load(root/"results/analysis/predictions.npz") as f:
        grids=dict(f)
    centers=grids["published"][0]
    errors=grids["published"][1:].std(axis=0,ddof=1)
    data=grids["experimental_data"]
    exp=np.sqrt(np.diag(grids["fitting_covariance"]))
    slices=grids["kinematics"].T
    x,q2,_=slices
    names=list(dict.fromkeys(grids["dataset"]))
    fig, axes=plt.subplots(len(names),3,figsize=(11.2,6.5),squeeze=False,layout="constrained")
    for i,name in enumerate(names):
        sel=grids["dataset"] == name
        unique=np.unique(q2[sel])
        panels=unique[np.round((len(unique)-1)*np.array([.25,.55,.8])).astype(int)]
        for j,Q in enumerate(panels):
            a=axes[i,j]
            k=np.flatnonzero(sel & (q2==Q))
            k=k[np.argsort(x[k])]
            a.errorbar(x[k],data[k],yerr=exp[k],fmt="o",color="#313944",lw=.75,ms=2.8,label="H1 + ZEUS")
            a.plot(x[k],centers[k],color="#16716c",lw=1.4,label="Postfit member 0")
            a.fill_between(x[k],centers[k]-errors[k],centers[k]+errors[k],color="#5eaa9d",alpha=.25,lw=0)
            label="e⁻p" if "EM-" in name else "e⁺p"
            a.set(xscale="log",title=label+rf", $Q^2={Q:g}$ GeV$^2$",xlabel=r"$x_{\rm Bj}$")
            a.xaxis.set_minor_formatter(NullFormatter())
            if j==0:
                a.set_ylabel(r"$\sigma_{r,\rm NC}$")
            a.grid(alpha=.16)
    axes[0,0].legend(frameon=False,fontsize=8)
    save(fig,out,"fit-data-theory")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    figures(args.root,args.output)
