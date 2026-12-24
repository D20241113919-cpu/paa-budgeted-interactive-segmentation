"""Plot only measured, locally verified T4 SAM timing summaries."""
from __future__ import annotations
import argparse,csv
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .common import ROUNDS,sha
PIN="273102f3"
NAME={"sam2-tiny":"SAM 2.1 Tiny","sam2-small":"SAM 2.1 Small"}
COL={"sam2-tiny":"#166780","sam2-small":"#B94942"}
def render(src,dest):
    data=defaultdict(dict)
    content_hash=sha(src)
    if not content_hash.startswith(PIN):raise ValueError("Unexpected verified source timing summary")
    with open(src,newline="") as f:
        for q in csv.DictReader(f):
            k=int(q["clicks"]);w=(q["model"],q["cache"])
            if w[0] not in NAME or w[1] not in ("cold","warm") or int(q["n"])!=120 or k not in ROUNDS or k in data[w]:
                raise ValueError(f"Incomplete or changed measurement design: {q}")
            data[w][k]=q
    if len(data)!=4 or any(set(x)!=set(ROUNDS) for x in data.values()):raise ValueError("Missing measured timing cell.")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.4,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":"#253248",
                         "axes.titlesize":10.5,"figure.facecolor":"white"})
    fig, (a,b)=plt.subplots(1,2,figsize=(8.9,3.77),gridspec_kw={"width_ratios":[1.35,1]})
    a.set(title="A  Synchronized end-to-end path",xlabel="Nominal clicks",ylabel="Median wall time (milliseconds)",xticks=ROUNDS)
    for mode in NAME:
        for cond,linem,mark in (("cold","-","o"),("warm","--","s")):
            y=[1000*float(data[mode,cond][j]["wall_median_s"]) for j in ROUNDS]
            a.plot(ROUNDS,y,label=f"{NAME[mode]}, {cond}",color=COL[mode],ls=linem,marker=mark,lw=1.8,ms=4)
    a.grid(axis="y",color="#E0E6E9",linewidth=.6); a.legend(frameon=False,fontsize=8,loc="upper left")
    x=np.arange(2)
    for j,(cond,clr) in enumerate((("cold","#D9673F"),("warm","#287C79"))):
        vals=[int(data[m,cond][10]["peak_allocation_max_B"])/(1024**2) for m in NAME]
        bars=b.bar(x+(j-.5)*.29,vals,width=.23,label=cond.capitalize(),color=clr)
        b.bar_label(bars,labels=[f"{p:.0f}" for p in vals],padding=3,fontsize=8)
    b.set(title="B  Peak allocated memory at ten clicks",ylabel="Maximum allocation (MiB)",xticks=x,xticklabels=list(NAME.values()),ylim=(0,610))
    b.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.14),ncol=2,fontsize=8)
    fig.subplots_adjust(left=.09,right=.97,top=.80,bottom=.23,wspace=.31)
    fig.text(.09,.93,"Actual Tesla T4 timing: matched 30-photo panel",size=14,weight="bold",color="#1C2D43")
    fig.text(.09,.09,"Four path observations per photograph and cache setting. Cold rebuilds the embedding; the model is already loaded.",size=8,color="#36465B")
    fig.text(.09,.045,"Commissioning evidence only. No CPU speedup, rank, or matched full-run claim. Source SHA-256: "+content_hash[:12],size=8,color="#36465B")
    dest.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest.with_suffix(".pdf"),metadata={"Title":"Verified Tesla T4 timing","Subject":"Measured matched cache conditions"})
    fig.savefig(dest.with_suffix(".png"),dpi=300)
    plt.close(fig)
    print(content_hash)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path);p.add_argument("destination",type=Path);a=p.parse_args()
    render(a.source,a.destination)
if __name__=="__main__":main()
