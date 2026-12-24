"""Outcome-blind frozen frame registry and overlap audit."""
from collections import defaultdict, Counter
import argparse,csv,hashlib,json,re,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from .common import ROOT,BASE,INPUT,ARCHIVES, ROUNDS, RULES, EXPECTED_INPUT, atomic_json, read_images, seed,sha,verify,zip_paths
def canonical(k):
    return re.sub(r"^([0-9]+)[a-z]+$",r"\1",k.lower()).lstrip("0") or "0"
def normalized_clicks(clicks, w,h):
    return {(min(w-1,max(0,round((x+.5)*w/ow-.5))), min(h-1,max(0,round((y+.5)*h/oh-.5))))
            for x,y,ow,oh in clicks if min(ow,oh)>0 and 0<=x<ow and 0<=y<oh}
def paths(z,ds):
    img,mask={"berkeley":("images","masks"),"grabcut":("data_GT","boundary_GT")}.get(ds,("img","gt"))
    return zip_paths(z,img,{".jpeg",".jpg",".png",".bmp"}),zip_paths(z,mask,{".png",".bmp"})
def build():
    for fn in EXPECTED_INPUT:
        if fn.startswith("inputs/"):verify(fn)
    manifest_names={"original_coco":"coco_manifest.json","reserved_coco":"coco_manifest_transfer.json"}
    sums={"original_coco":"eede18a04b6443e6d5cc4d567aef636ae96a02a8dada820f0511918d20be66c9",
          "reserved_coco":"b2f8356754616d3683976f2f0069c9f1a313d5cb07f5e873590da911018c8b79"}
    registry=[]
    for ds,name in manifest_names.items():
        path=BASE/name
        assert sha(path)==sums[ds]
        for g in json.loads(path.read_text())["category_groups"]:
            for f in g["frames"]:
                registry.append(dict(dataset=ds,stratum=g["category"],id=f["id"],source=f["source"],
                                     image=f["img"],mask=f["mask"],points=f["points"],historical="original"))
    with zipfile.ZipFile(BASE/"CV_DAVIS_Holdout_Tiny_Checkpoint.zip") as z:
        davis_name="cv_davis_holdout/selected_frames.json"
        davis=json.loads(z.read(davis_name))
    for za in ("DAVIS_Small_Results.zip","DAVIS_SimpleClick_Results.zip"):
        with zipfile.ZipFile(BASE/za) as z:
            assert json.loads(z.read("selected_frames.json"))==davis
    with zipfile.ZipFile(INPUT/"davis.zip") as z:
        im,ma=paths(z,"davis")
        for g in davis:
            for f in g["frames"]:
                k=f["id"]
                registry.append(dict(dataset="davis",stratum=g["sequence"],id=k,source=g["sequence"],
                                     image=im[k],mask=ma[k],points=f["points"],historical="original"))
    hists=defaultdict(set)
    with zipfile.ZipFile(BASE/"Click_Full_Run_Results.zip") as z:
        for row in json.loads(z.read("panel_manifest.json"))["rows"]:
            hists[row["dataset"].lower()].add((canonical(row["id"]),"prior paired pilot"))
    for fn in ("boundary_tiny.json","boundary_small.json"):
        j=json.loads((BASE/fn).read_text())
        if isinstance(j,dict): j=j.get("rows",[])
        for row in j:
            if "id" in row: hists["berkeley"].add((canonical(row["id"]),"prior boundary pilot"))
    p=(BASE/"boundary_priority.py").read_text()
    part=re.search(r"PRIOR=set\('([^']+)'.split",p).group(1).split()
    for x in part:hists["berkeley"].add((canonical(x),"prior boundary exclusion list"))
    clicks=defaultdict(list)
    mapper={"COCO":"original_coco","DAVIS":"davis","Berkeley":"berkeley","GrabCut":"grabcut"}
    with (INPUT/"clicks.csv").open() as f:
        for r in csv.DictReader(f):
            if r["click_type"]=="first" and r["dataset"] in mapper:
                clicks[mapper[r["dataset"]],r["image_stem"]].append(tuple(int(r[k]) for k in ("x","y","w","h")))
    accounting=[]; classic_all=[]
    for ds in ("berkeley","grabcut"):
        with zipfile.ZipFile(INPUT/ARCHIVES[ds]) as z:
            im,ma=paths(z,ds)
            eligible=[]
            for k in sorted(im.keys() | ma.keys()):
                r=dict(dataset=ds,id=k,source=canonical(k),image=im.get(k),mask=ma.get(k))
                reasons=[]
                if k not in im or k not in ma:
                    accounting.append({"dataset":ds,"id":k,"reason":"unpaired asset"});continue
                a,gt,v=read_images(z,r)
                w,h=a.size
                observed=normalized_clicks(clicks[ds,k],w,h)
                pts=[(x,y) for x,y in observed if gt[y,x] and v[y,x]]
                tags=sorted(t for key,t in hists[ds] if key==canonical(k))
                thumb=np.asarray(a.resize((24,24),Image.Resampling.BILINEAR),dtype=np.int16)
                classic_all.append((ds,k,thumb,tags))
                if len(pts)<5:
                    accounting.append({"dataset":ds,"id":k,"reason":"fewer than 5 unique valid foreground human starts",
                                       "raw_mapped_unique":len(observed),"valid_unique":len(pts),"historical_tags":tags})
                    continue
                selected=sorted(pts,key=lambda pt:seed("paa-v1-start",ds,k,*pt))[:5]
                r.update(points=[list(x) for x in selected],eligible_starts=len(pts),
                         historical="earlier_dataset; source-id exposure audited below" if not tags else "earlier source alias/pilot",
                         historical_tags=tags,area=float(gt.sum()/v.sum()))
                eligible.append(r)
                accounting.append({"dataset":ds,"id":k,"reason":"all eligible used","valid_unique":len(pts),"historical_tags":tags})
            # Match areas into triples for balanced finite-panel replays;
            # ranking uses ground-truth size, never a model outcome. Retain 1–2-frame final block.
            eligible.sort(key=lambda r:(r["area"],seed("paa-v1-area-tie",r["dataset"],r["id"])))
            for i,r in enumerate(eligible):
                r["stratum"]=f"area-block-{i//3:03d}"
                registry.append(r)
    for ds in ARCHIVES:
        with zipfile.ZipFile(INPUT/ARCHIVES[ds]) as z:
            for r in (r for r in registry if r["dataset"]==ds):
                a,gt,v=read_images(z,r);w,h=a.size
                xy=normalized_clicks(clicks["original_coco" if ds=="reserved_coco" else ds,r["id"]],w,h)
                if not all(tuple(p) in xy for p in r["points"]):
                    raise ValueError(f"Start not in pinned RClicks table: {ds}/{r['id']}")
                r["outside_gt_recorded_starts"]=[i for i,(x,y) in enumerate(r["points"]) if not(gt[y,x] and v[y,x])]
                r["shape"]=[h,w]
                m=hashlib.sha256()
                m.update(f"{h}x{w}:".encode());m.update(np.asarray(a).tobytes())
                r["rgb_sha256"]=m.hexdigest()
                r["image_encoded_sha256"]=hashlib.sha256(z.read(r["image"])).hexdigest()
                r["annotation_encoded_sha256"]=hashlib.sha256(z.read(r["mask"])).hexdigest()
    duplicate_rgb=[]
    for i,a in enumerate(registry):
        for b in registry[i+1:]:
            if a["rgb_sha256"]==b["rgb_sha256"]:
                duplicate_rgb.append([[a["dataset"],a["id"]],[b["dataset"],b["id"]]])
    suspect=[];per_source=defaultdict(set)
    for i,(ds,k,q,tags) in enumerate(classic_all):
        for ds2,k2,q2,tags2 in classic_all[i+1:]:
            mad=float(np.abs(q-q2).mean())
            if mad>=2 and canonical(k)!=canonical(k2):continue
            if canonical(k)==canonical(k2) or mad<2:
                if ds!=ds2 or tags or tags2 or canonical(k)==canonical(k2):
                    suspect.append(dict(a=[ds,k],b=[ds2,k2],mad_24x24=mad,
                                        same_canonical_id=canonical(k)==canonical(k2),prior_a=tags,prior_b=tags2))
                    if tags2:per_source[ds,k].update(tags2)
                    if tags:per_source[ds2,k2].update(tags)
    for r in registry:
        if r["dataset"] in ("berkeley","grabcut"):
            r["historical_tags"]=sorted(set(r["historical_tags"])|per_source[r["dataset"],r["id"]])
    # Use no data or overlap metric to remove images from the main registry.
    assert len({(r["dataset"],r["id"]) for r in registry})==len(registry)
    names=list(ARCHIVES)
    by={ds:[r for r in registry if r["dataset"]==ds] for ds in names}
    groups={ds:Counter(r["stratum"] for r in rows) for ds,rows in by.items()}
    for ds in names:
        assert by[ds]
    m={"schema":"paa-revision-manifest-v1","records":registry,"click_rounds":ROUNDS,"rules":RULES,
       "design_notes":"Original starts and class/video groupings unchanged; classic eligibility is data-only, five unique valid RClicks starts. Main panel retains duplicate/previously exposed rows, documented sensitivity clusters them."}
    atomic_json(ROOT/"data_manifests"/"frozen_panel.json",m)
    audit={"sample_accounting":accounting,"classic_overlap_candidates":suspect,"exact_rgb_matches":duplicate_rgb,
           "frames":{ds:len(rows) for ds,rows in by.items()},
           "start_counts":{ds:sum(len(r["points"]) for r in rows) for ds,rows in by.items()},
           "strata_sizes":{ds:dict(Counter(groups[ds].values())) for ds in names},
           "classic_source_exposure":{ds:sum(bool(r["historical_tags"]) for r in by[ds]) for ds in ("berkeley","grabcut")},
           "outside_gt_recorded":{ds:sum(len(r["outside_gt_recorded_starts"]) for r in rows) for ds,rows in by.items()},
           "cohort_source_overlap":sorted({r["source"] for r in by["original_coco"]}&{r["source"] for r in by["reserved_coco"]}),
           "clicks_sha256":sha(INPUT/"clicks.csv")}
    atomic_json(ROOT/"data_manifests"/"provenance_audit.json",audit)
    print({k:v for k,v in audit.items() if k not in ("sample_accounting","classic_overlap_candidates","exact_rgb_matches")})
if __name__=="__main__":build()

