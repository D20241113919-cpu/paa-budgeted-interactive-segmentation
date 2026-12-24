"""Stage a local per-click metrics candidate from complete verified analysis only.

No publication, transfer, or rights grant. No source case titles, coordinates,
image pixels, labels, prediction masks, native tensors, or machine paths.
"""
from __future__ import annotations
import argparse,csv,gzip,io,json,math,os,tempfile
from pathlib import Path
from paaeval.atomic_native_seal import seal_no_replace
from paaeval.common import RULES,sha,atomic_json
from scripts.prepare_rights_filtered_aggregate import validate_for_staging,PRIMARY,EXPECTED_DOMAINS

RAW=('dataset','stratum','image_id','model','device','policy','seed','start_index','nominal_click','actual_click_count','iou')
SAFE=('cohort','group_ordinal','frozen_case_ordinal','checkpoint','device','policy','policy_seed',
      'observed_start_ordinal','nominal_click','actual_click_count','iou')
ALLOWED_DEVICES=frozenset(('cpu','cuda','mps'))

def verified_stream(reader,rows,models):
    if tuple(reader.fieldnames or ())!=RAW:
        raise ValueError('Unrecognized original per-click metrics table schema.')
    groups={d:{s:j for j,s in enumerate(sorted({q['stratum'] for q in rows if q['dataset']==d}),1)}
            for d in {row['dataset'] for row in rows}}
    ordered=sorted(enumerate(rows,1),key=lambda a:(a[1]['dataset'],a[1]['id']))
    for num,row in ordered:
        d=row['dataset'];st=row['stratum'];ident=row['id'];group=groups[d][st]
        for m in sorted(models):
            previous_device=None
            for pol,seed in sorted(RULES):
                for start in range(len(row['points'])):
                    last=0
                    for k in range(1,11):
                        x=next(reader,None)
                        if x is None or None in x or len(x)!=len(RAW):
                            raise ValueError('The measured original per-click table ended before the full scope.')
                        want=(d,st,ident,m,pol,str(seed),str(start),str(k))
                        got=tuple(x[q] for q in ('dataset','stratum','image_id','model','policy','seed','start_index','nominal_click'))
                        if got!=want:
                            raise ValueError('Unexpected, duplicate, or missing scientific outcome row.')
                        device=x['device']
                        if device not in ALLOWED_DEVICES or (previous_device is not None and previous_device!=device):
                            raise ValueError('Unexpected change of device inside a fixed case/model record.')
                        previous_device=device
                        actual=int(x['actual_click_count']);value=float(x['iou'])
                        if (not math.isfinite(value) or not 0<=value<=1 or
                            not (1<=actual<=k) or actual-last not in (0,1) or (k>1 and last<k-1 and actual!=last)):
                            raise ValueError('Invalid saved actual click progression or numerical output.')
                        last=actual
                        # Reproduce the original measured decimal exactly.
                        yield [d,group,num,m,device,pol,seed,start+1,k,actual,x['iou']]
    if next(reader,None) is not None:
        raise ValueError('Unexpected rows outside the frozen primary scope.')

def convert(source,dest,records,models):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError('Existing staged results remain immutable.')
    with tempfile.NamedTemporaryFile(dir=dest.parent,prefix="filtered_click_",suffix=".part",delete=False) as raw:
        stage=Path(raw.name)
        with gzip.open(source,'rt',encoding='utf-8',newline='') as f:
            with gzip.GzipFile(fileobj=raw,filename='',mode='wb',mtime=0,compresslevel=6) as gz:
                with io.TextIOWrapper(gz,encoding='utf-8',newline='') as output:
                    w=csv.writer(output,lineterminator='\n');w.writerow(SAFE)
                    n=0
                    for x in verified_stream(csv.DictReader(f),records,models):w.writerow(x);n+=1
        raw.flush();os.fsync(raw.fileno())
    seal_no_replace(stage,dest)
    return n

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--completed-analysis',required=True,type=Path)
    p.add_argument('--manifest',required=True,type=Path)
    p.add_argument('--local-rights-review-directory',required=True,type=Path)
    a=p.parse_args()
    proof,p_sha=validate_for_staging(a.completed_analysis)
    flat=a.completed_analysis/'click_level_metrics.csv.gz'
    if not flat.is_file() or flat.is_symlink() or proof['tables'].get(flat.name)!=sha(flat):
        raise ValueError('No complete, traceably sealed measured per-click table to stage.')
    if sha(a.manifest)!=proof['manifest_SHA256']:
        raise ValueError('The scientific receipt refers to a different frozen panel.')
    rows=json.loads(a.manifest.read_text())['records']
    if len(rows)!=467 or set(q['dataset'] for q in rows)!=EXPECTED_DOMAINS:
        raise ValueError('The exact completed primary scope is required.')
    if len({(q['dataset'],q['id']) for q in rows})!=len(rows) or any(len(q['points'])!=5 for q in rows):
        raise ValueError('Duplicate or incomplete frozen case definitions.')
    out=a.local_rights_review_directory
    out.mkdir(parents=True,exist_ok=False)
    dest=out/'primary_per_click_metrics_for_rights_review.csv.gz'
    n=convert(flat,dest,rows,proof['fully_matched_models'])
    if n!=467*len(PRIMARY)*5*len(RULES)*10:raise RuntimeError('Unexpected measured per-click cardinality.')
    if sha(flat)!=proof['tables'][flat.name] or sha(a.manifest)!=proof['manifest_SHA256']:
        raise RuntimeError('The sealed source changed during local preparation; no accepted candidate receipt is written.')
    atomic_json(out/'private_candidate_receipt.json',dict(
        scope='Local rights review only. No rights grant, publication or transfer.',
        source_analysis_receipt_sha256=p_sha,source_measured_flat_sha256=proof['tables'][flat.name],
        frozen_manifest_sha256=proof['manifest_SHA256'],rows=n,scope_note='Complete matched primary table only; optional panels require separate review.',
        public_candidate_table_sha256=sha(dest),fields=list(SAFE),
        ordinality='Case positions use the pinned registry, starts use positions of recorded clicks, and group numbers follow sorted order within a cohort. These are reproducible ordinal references, not anonymization.',
        exclusions='No original image, subgroup, or record title, coordinates, masks, logits, raw image transforms, file paths, or participant identifiers.',
        permission='Author and third-party reuse rights must be independently confirmed before any external sharing.'))
    print('Prepared local, unshared rights-review candidate for',n,'complete existing measured outcomes.')

if __name__=='__main__':main()
