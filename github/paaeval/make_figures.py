"""Paper plots from completed empirical data and precomputed replay summaries."""
import argparse,json
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"ps.fonttype":42,
                     "font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                     "figure.dpi":135,"axes.labelsize":9})
COL={"wide":"#1170AA","deep":"#CA562C","uniform_balanced":"#0B9D77",
     "unequal_balanced":"#A95687","neyman_cost":"#A48915",
     "pilot_paired_variance":"#657A89","pilot_model_selection":"#1D2E48","oracle_variance":"#A5A5A5"}
DISPLAY={"wide":"Wide","deep":"Deep","uniform_balanced":"Balanced","unequal_balanced":"Unequal balanced",
         "neyman_cost":"Neyman-style","pilot_paired_variance":"Pilot/paired variance",
         "pilot_model_selection":"Pilot/choice","oracle_variance":"Oracle"}
DOM={"original_coco":"Original COCO-MVal","reserved_coco":"Reserved COCO-MVal","davis":"DAVIS",
     "berkeley":"Berkeley","grabcut":"GrabCut","tetris":"TETRIS"}
def finish(fig,name):
    fig.tight_layout()
    fig.savefig(name.with_suffix(".pdf"),bbox_inches="tight")
    fig.savefig(name.with_suffix(".png"),dpi=300,bbox_inches="tight")
    plt.close(fig)
def plots(a):
    a.output.mkdir(parents=True,exist_ok=True)
    des=json.loads((a.results/"round_descriptives.json").read_text())
    allocation=json.loads((a.results/"budget_comparisons.json").read_text())
    chosen=[x for x in des if x["policy"]==a.policy and len(x["model_set"])==max(len(q["model_set"]) for q in des)]
    dss=sorted({x["target"] for x in chosen})
    if not chosen:raise ValueError("No complete descriptive outcomes for the requested policy")
    fig,ax=plt.subplots(1,len(dss),figsize=(2.55*len(dss),2.65),sharey=True,squeeze=False)
    for i,ds in enumerate(dss):
        vals=sorted([r for r in chosen if r["target"]==ds],key=lambda q:q["round"])
        xx=[r["round"] for r in vals];yy=np.asarray([r["means"] for r in vals])*100
        assert xx==[1,2,3,5,10],(ds,xx)
        for j,m in enumerate(vals[0]["model_set"]):
            ax[0,i].plot(xx,yy[:,j],marker="o",ms=3,lw=1.3,label=m if i==0 else None)
        ax[0,i].set(title=DOM.get(ds,ds),xlabel="Total clicks",xticks=xx)
    ax[0,0].set_ylabel("Mean IoU (%)")
    fig.legend(loc="lower center",ncol=4,frameon=False,bbox_to_anchor=(.5,-.10))
    finish(fig,a.output/"iou_vs_clicks")
    base=chosen[0]["model_set"]
    for name,key,scale,label in [
       ("rmse_vs_clicks","rmse_gaps",100,"RMS paired-gap RMSE (IoU points)"),
       ("wrong_choice_vs_clicks","wrong_rate",100,"Wrong choice (%)"),
       ("practically_wrong_choice_vs_clicks","practical_wrong_rate",100,"Regret > 1 IoU point (%)"),
       ("regret_vs_clicks","regret",100,"Selection regret (IoU points)")]:
        fig,ax=plt.subplots(1,len(dss),figsize=(2.55*len(dss),2.65),sharey=True,squeeze=False)
        for i,ds in enumerate(dss):
            keep=[r for r in allocation if r["target"]==ds and r["policy"]==a.policy and r["model_set"]==base]
            budgets=sorted({r["budget"] for r in keep});cap=budgets[len(budgets)//2]
            vals=sorted([r for r in keep if r["budget"]==cap],key=lambda q:q["clicks"])
            if [r["clicks"] for r in vals] != [1,2,3,5,10]:
                raise ValueError("Required click/cap comparison is incomplete")
            for method,clr in COL.items():
                ix=[];iy=[]
                for r in vals:
                    rec=r["results"][method]["metrics"]
                    ix.append(r["clicks"])
                    if key not in rec:
                        iy.append(np.nan)
                        if method=="pilot_model_selection":
                            ax[0,i].plot([r["clicks"]],[.025],"x",transform=ax[0,i].get_xaxis_transform(),clip_on=False,color=clr,ms=3.8)
                        continue
                    v=rec[key]
                    iy.append((float(np.sqrt(np.mean(np.asarray(v)**2))) if isinstance(v,list) else v)*scale)
                if np.isfinite(iy).any():
                    ax[0,i].plot(ix,iy,marker="o",ms=2.8,lw=1.3,color=clr,ls="--" if method=="oracle_variance" else "-",
                                 label=DISPLAY[method] if i==0 else None)
            ax[0,i].set(title=f"{DOM.get(ds,ds)} ({cap} traj.)",xlabel="Total clicks",xticks=[1,2,3,5,10])
        ax[0,0].set_ylabel(label)
        handles,labels=ax[0,0].get_legend_handles_labels()
        from matplotlib.lines import Line2D
        handles.append(Line2D([0],[0],color=COL["pilot_model_selection"],marker="x",lw=0))
        labels.append("Pilot infeasible")
        fig.legend(handles,labels,loc="lower center",ncol=4,frameon=False,bbox_to_anchor=(.5,-.24))
        finish(fig,a.output/name)
    fig,ax=plt.subplots(1,len(dss),figsize=(2.55*len(dss),2.65),sharey=True,squeeze=False)
    for i,d in enumerate(dss):
        out=sorted([x for x in chosen if x["target"]==d],key=lambda q:q["round"])
        vals=np.asarray([np.asarray(x["variance_components"]).mean(axis=1) for x in out])*10000
        n=np.asarray([x["round"] for x in out]);bot=np.zeros(len(n))
        for j,(lab,col) in enumerate(zip(("Image","Start","Seed"),("#1170AA","#C65330","#559B88"))):
            ax[0,i].bar(n,vals[:,j],width=.7,bottom=bot,color=col,label=lab if i==0 else None)
            bot+=vals[:,j]
        ax[0,i].set(title=DOM.get(d,d),xlabel="Total clicks",xticks=n)
    ax[0,0].set_ylabel("Pair-averaged variance (IoU points²)")
    fig.legend(loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(.5,-.10))
    finish(fig,a.output/"variance_components")
    if a.timing:
        sd=defaultdict(list)
        inventories={}
        for p in a.timing:
            t=json.loads(p.read_text())
            if t["meta"]["policy"]!=a.policy:continue
            tag=t["meta"]["model"]+" / "+t["meta"]["device"]
            if tag in inventories:raise ValueError(f"Duplicate timing profile for {tag}")
            identities={(r["dataset"],r["id"]) for r in t["rows"]}
            if len(identities)!=30 or len(t["rows"])!=30:raise ValueError(f"Incomplete 30-photo instrumented timing profile for {tag}")
            inventories[tag]=(t["meta"]["manifest_sha256"],identities)
            for r in t["rows"]:
                for c in r["records"]:
                    for v in c["steps"]:sd[tag,c["condition"],v["k"]].append(v["wall_s"])
        if not sd:return
        raw_inventories=list(inventories.values())
        if any(z!=raw_inventories[0] for z in raw_inventories):
            raise ValueError("Timing plot received different manifests or observed case identities")
        m=sorted({x[0] for x in sd});fig,ax=plt.subplots(1,len(m),figsize=(2.8*len(m),2.65),sharey=True,squeeze=False)
        for j,tag in enumerate(m):
            for condition,color in (("cold","#1A5F91"),("warm","#B94C23")):
                k=[1,2,3,5,10]
                v=[np.median(sd[tag,condition,i]) for i in k]
                ax[0,j].plot(k,v,lw=1.4,marker="o",ms=3,label=condition.capitalize(),color=color)
            ax[0,j].set(title=tag,xlabel="Total clicks",xticks=k)
        ax[0,0].set_ylabel("Median wall time (s)")
        ax[0,0].legend(frameon=False);finish(fig,a.output/"runtime_vs_clicks")
def cross_checks(result_path,out):
    from .common import sha
    import math
    receipt=result_path/"completed_panel_analysis_receipt.json"
    if not receipt.is_file():
        raise ValueError("Complete analysis receipt required for cross-policy diagnostics")
    meta=json.loads(receipt.read_text())
    for name,val in meta["tables"].items():
        if sha(result_path/name)!=val:raise ValueError(f"Unverified changed final table: {name}")
    q=json.loads((result_path/"full_panel_diagnostics.json").read_text())
    rank=q["policy_comparisons"]
    mset=max((x["model_set"] for x in rank),key=len)
    targets=sorted(set(r["target"] for r in rank))
    fig,ax=plt.subplots(1,len(targets),figsize=(2.55*len(targets),2.55),sharey=True,squeeze=False)
    for i,d in enumerate(targets):
        for pa,pb in (("P1","P2"),("P1","P3"),("P2","P3")):
            series=sorted([r for r in rank if r["target"]==d and r["model_set"]==mset and (r["from_policy"],r["to_policy"])==(pa,pb)],key=lambda r:r["round"])
            assert [r["round"] for r in series]==[1,2,3,5,10]
            ax[0,i].plot([r["round"] for r in series],[sum(t["strict_reversal"] for t in r["paired_gaps"]) for r in series],
                marker="o",ms=3,alpha=.8,label=f"{pa} vs {pb}" if i==0 else None)
        ax[0,i].set(title=DOM[d],xlabel="Total clicks",xticks=[1,2,3,5,10],ylim=(-.35,math.comb(len(mset),2)+.35))
    ax[0,0].set_ylabel("Reversed finite-panel model pairs")
    fig.legend(ncol=3,loc="lower center",bbox_to_anchor=(.5,-.12),frameon=False)
    finish(fig,out/"rank_reversal_by_policy")
    fig,ax=plt.subplots(1,len(targets),figsize=(2.6*len(targets),2.75),sharey=True,squeeze=False)
    for j,d in enumerate(targets):
        for p,col in (("P1","#1170AA"),("P2","#CA562C"),("P3","#0B9D77")):
            rows=[r for r in q["proposed_and_baseline_allocations"] if r["target"]==d and r["model_set"]==mset and r["policy"]==p and r["method"]=="pilot_model_selection"]
            caps=sorted(set(r["cap"] for r in rows))
            k=sorted([r for r in rows if r["cap"]==max(caps)],key=lambda r:r["round"])
            assert [r["round"] for r in k]==[1,2,3,5,10]
            ax[0,j].plot([r["round"] for r in k],[np.nan if r["image_count"] is None else r["image_count"] for r in k],
                         marker="o",ms=3,alpha=.8,color=col,label=p if j==0 else None)
            for rr in k:
                if rr["image_count"] is None:
                    ax[0,j].plot([rr["round"]],[.025],marker="x",transform=ax[0,j].get_xaxis_transform(),color=col)
        ax[0,j].set(title=DOM[d],xlabel="Total clicks",xticks=[1,2,3,5,10])
    ax[0,0].set_ylabel("Images planned by charged pilot")
    fig.legend(ncol=3,loc="lower center",bbox_to_anchor=(.5,-.12),frameon=False)
    finish(fig,out/"allocation_image_count_by_policy")
def cli():
    p=argparse.ArgumentParser()
    p.add_argument("--results",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--policy",choices=["P1","P2","P3"],default="P1")
    p.add_argument("--timing",type=Path,nargs="*")
    p.add_argument("--all-policies",action="store_true",help="Require a complete analysis receipt and render the three policies and cross-policy diagnostics.")
    a=p.parse_args()
    if not a.all_policies:
        plots(a)
        return
    base=a.output;base.mkdir(parents=True,exist_ok=True)
    cross_checks(a.results,base)
    for policy in ("P1","P2","P3"):
        a.policy=policy;a.output=base/policy
        plots(a)
if __name__=="__main__":cli()

