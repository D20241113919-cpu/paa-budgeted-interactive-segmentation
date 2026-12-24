"""Plot complete observed SAM timings; not a standalone hardware/quality ranking."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .common import ROUNDS,sha

def plot(src,dst):
    q=json.loads(src.read_text())
    assert q["matched_models"]==2 and len(q["rows"])==20
    by={}
    for x in q["rows"]:
        index=x["model"],x["cache"],x["clicks"]
        assert index not in by and x["total_records_per_device"]==120
        by[index]=x
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"axes.spines.right":False,
                         "axes.spines.top":False,"font.size":9.6,"axes.titleweight":"semibold",
                         "axes.edgecolor":"#253248","figure.facecolor":"white"})
    models=(("sam2-tiny","A  SAM 2.1 Tiny"),("sam2-small","B  SAM 2.1 Small"))
    colors={"cpu":"#B74B3F","T4":"#177E82"}
    fig,ax=plt.subplots(1,2,figsize=(8.7,4.1),sharey=True)
    for i,(model,label) in enumerate(models):
        for j,device in enumerate(("cpu","T4")):
            for cond,style,marker in [("cold","-","o"),("warm","--","s")]:
                v=[1e3*by[model,cond,k][("cpu" if device=="cpu" else "t4")+"_median_wall_seconds"] for k in ROUNDS]
                if any(z<=0 for z in v):raise ValueError("Invalid recorded latency")
                ax[i].plot(ROUNDS,v,color=colors[device],ls=style,marker=marker,ms=4.5,lw=1.8,
                           label=f"{device.upper()} {cond}" if i==0 else None)
        ax[i].set_yscale("log")
        ax[i].set(title=label,xlabel="Nominal clicks",xticks=ROUNDS,ylim=(8,18000))
        ax[i].set_yticks([10,100,1000,10000],["10","100","1,000","10,000"])
        ax[i].grid(axis="y",which="major",color="#DCE4E6",lw=.65)
    ax[0].set_ylabel("Median end-to-end elapsed time (ms; log scale)")
    ax[0].legend(loc="lower right",frameon=False,fontsize=8.2,ncol=2)
    fig.subplots_adjust(left=.11,right=.97,bottom=.26,top=.78,wspace=.28)
    fig.text(.11,.93,"Observed CPU and Tesla T4 times on matched inputs",color="#1D2F45",weight="bold",size=14)
    fig.text(.11,.135,"30 fixed photos and two recorded starts; 120 measured paths per cache setting and model on each device.",size=8.1,color="#34475B")
    fig.text(.11,.088,"Cold recomputes the embedding after model loading. CPU measurements ran beside other workloads;",size=8.1,color="#34475B")
    fig.text(.11,.041,"implementation/load differ. This is not an isolated hardware speedup or a segmentation ranking.",size=8.1,color="#34475B")
    dst.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(dst.with_suffix(".pdf"),metadata={"Title":"Observed CPU and Tesla T4 time","Subject":"Matched images and starts, before formal research outcomes"})
    fig.savefig(dst.with_suffix(".png"),dpi=300);plt.close(fig)
    print("Verified source hash",sha(src),"20 real median rows rendered")
def main():
    p=argparse.ArgumentParser();p.add_argument("summary",type=Path);p.add_argument("destination",type=Path)
    a=p.parse_args();plot(a.summary,a.destination)
if __name__=="__main__":main()
