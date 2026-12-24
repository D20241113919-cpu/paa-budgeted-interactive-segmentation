"""Independent metadata controls on the actual sealed primary output prefix.

This checks exact logical execution bookkeeping without inspecting performance
contrasts, changing results or re-running any predictor.
"""
from __future__ import annotations
import argparse,hashlib,json,math,zipfile
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from paaeval.common import RULES,sha,correction_seed,atomic_json,ROOT

MODELS=('sam2-tiny','sam2-small','ritm','simpleclick')

def tup(frame,model,digest,path):
    with zipfile.ZipFile(path) as z:
        raw=z.read('metrics.json')
        q=json.loads(raw)
        member=z.getinfo('mask_packbits.bin')
        if path.is_symlink() or 'native_logits/index.json' in z.namelist() or q.get('logits_record'):
            raise ValueError('This optional operational check expects only the original primary mask archive prefix.')
    if q['frame']!=frame or q['meta']['model']!=model or q['meta']['manifest_sha256']!=digest:
        raise ValueError('Wrong case, registered manifest, or checkpoint in primary data.')
    c=q['meta']
    if c['max_clicks']!=10 or c['policies']!=[list(q) for q in RULES] or c['device']!='cpu':
        raise ValueError('Wrong experimentally planned arm or device.')
    count=q['mask_count']
    if member.file_size!=count*math.ceil(math.prod(frame['shape'])/8):
        raise ValueError('Unexpected complete packed-mask member length.')
    refs=set(); masks=set();first={};seen=set()
    n=Counter()
    for t in q['trajectories']:
        start,policy,master=t['start_index'],t['policy'],t['seed']
        key=start,policy,master
        if key in seen or not 0<=start<5 or (policy,master) not in RULES:
            raise ValueError('Duplicate or unregistered fixed trajectory arm.')
        seen.add(key)
        click=[*frame['points'][start],1]
        if len(t['steps'])!=10 or t['first_click']!=click:
            raise ValueError('Wrong initial clicked point or skipped recorded horizons.')
        previous=None
        terminal=None
        pos=set()
        for k,s in enumerate(t['steps'],1):
            n['actual_step_states']+=1
            expected=correction_seed(frame,start,policy,master,k) if k>1 else None
            if s['k']!=k or s['prng_step_seed']!=expected or not 0<=s['mask_idx']<count:
                raise ValueError('Wrong declared correction seed or previous-state bookkeeping.')
            if k>1:n['seed_fingerprints_checked']+=1
            masks.add(s['mask_idx'])
            if s['closed'] is not None:
                if (previous is None or s['new_click'] is not None or s['decode_idx'] is not None
                        or s['mask_sha256']!=previous['mask_sha256'] or s['iou']!=previous['iou']
                        or (terminal is not None and terminal!=s['closed'])):
                    raise ValueError('A terminal carried state should reference the unchanged last actual result.')
                terminal=s['closed']
                n['terminal_carried_states']+=1
            else:
                idx=s['decode_idx']
                if terminal is not None or type(idx) is not int or not 0<=idx<len(q['decodes']):
                    raise ValueError('An active state has no valid actual decode or improperly resumes.')
                refs.add(idx)
                x,y,signed=s['new_click']
                if (x,y) in pos or signed not in (0,1) or not (0<=x<frame['shape'][1] and 0<=y<frame['shape'][0]):
                    raise ValueError('Invalid actual clicked pixel in the frozen processed image.')
                pos.add((x,y))
                if k==1:
                    init=(s['mask_sha256'],s['iou'],idx)
                    if s['new_click']!=click or first.setdefault(start,init)!=init:
                        raise ValueError('The identical start was not held fixed across all intervention policies.')
                n['active_prediction_states']+=1
            if s['actual_clicks']!=len(pos):
                raise ValueError('Click counter does not match actual history.')
            previous=s
    if len(seen)!=55 or len(first)!=5 or refs!=set(range(len(q['decodes']))) or masks!=set(range(count)):
        raise ValueError('Wrong arm cardinality or extra inaccessible archival state.')
    n.update(files=1,paths=len(seen),observed_forward_batches=len(refs),shared_start_controls=len(first))
    return dict(dataset=frame['dataset'],case=frame['id'],model=model,metrics_sha256=hashlib.sha256(raw).hexdigest(),control_count=dict(n))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',default=ROOT/'data_manifests/frozen_panel.json',type=Path)
    p.add_argument('--results',default=ROOT/'results/formal',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists() or a.output.is_symlink():raise FileExistsError(a.output)
    original=json.loads(a.manifest.read_text());digest=sha(a.manifest)
    frames={r['dataset']+'/'+r['id'].replace('/','_')+'.zip':r for r in original['records']}
    if len(frames)!=467:raise ValueError('Duplicate or wrong frozen image address list.')
    snapshots={m:sorted((a.results/(m+'-cpu')).glob('*/*.zip')) for m in MODELS}
    items=[];counts=Counter()
    begin=datetime.now(timezone.utc).isoformat()
    for m,paths in snapshots.items():
        for f in paths:
            key=f.parent.name+'/'+f.name
            if key not in frames:raise ValueError('Unexpected archive in the locked primary scope.')
            record=tup(frames[key],m,digest,f)
            items.append(record)
            counts.update(record['control_count'])
        print(m,len(paths),'sealed metadata records independently checked',flush=True)
    atomic_json(a.output,dict(scope='Execution-control audit of pre-existing canonical archive metadata. Counts only; no scientific score comparisons and no predictor re-inference. Whole ZIP/mask-byte and native-output validation are separate.',
                             fixed_manifest_sha256=digest,from_utc=begin,to_utc=datetime.now(timezone.utc).isoformat(),
                             exact_snapshot_counts={m:len(paths) for m,paths in snapshots.items()},
                             totals=dict(counts),checks=items))
    print('VERIFIED',dict(counts),flush=True)
if __name__=='__main__':main()
