"""Lossless start-level recovery for slow joint inference. Not used implicitly.

Existing model state, history, seed, and numerical operations are unchanged.
Every committed piece is one fully followed starting-click branch family.
"""
from __future__ import annotations
from collections import Counter
import hashlib,json,math,os,sys,time,zipfile
from pathlib import Path
import numpy as np
from . import trajectory
from .common import calc_iou,correction_seed,pick_corrective,sha

FMT='paa-start-checkpoint-v1'
MASK_FRAME=trajectory.FrameOutput
def manifest_key(frame,meta,configs,max_k):
    x=json.dumps([frame,meta,configs,max_k,FMT],allow_nan=False,sort_keys=True,separators=(',',':')).encode()
    return hashlib.sha256(x).hexdigest()

def partition_identity(q):
    return (q['frame']['dataset'],q['frame']['id'],q['meta']['model'])

def seal_piece(ref,piece,full_identity,start,spent):
    if ref.exists():raise FileExistsError('Refusing to replace a committed start checkpoint')
    piece.data['start_checkpoint']={'format':FMT,'identity':full_identity,'start':start,
                                    'measured_model_and_mask_work_s':spent}
    piece.save(ref)

def inspect_piece(ref,frame,meta,configs,k,digest,j):
    with zipfile.ZipFile(ref) as z:
        if z.testzip():raise ValueError('Partial/corrupt cold start checkpoint')
        p=json.loads(z.read('metrics.json'));bits=z.read('mask_packbits.bin')
    s=p['start_checkpoint']
    if (s['format'],s['identity'],s['start'])!=(FMT,digest,j) or p['frame']!=frame or p['meta']!=meta:
        raise ValueError('Wrong image, model, protocol or start in durable checkpoint')
    expected={(pol,ss,j) for pol,ss in configs}
    found={(r['policy'],r['seed'],r['start_index']) for r in p['trajectories']}
    if found!=expected or len(expected)!=len(p['trajectories']):raise ValueError('Incomplete or duplicate checkpoint paths')
    stride=math.ceil(math.prod(frame['shape'])/8)
    if p['mask_byte_stride']!=stride or len(bits)!=p['mask_count']*stride:
        raise ValueError('Wrong exact mask shape or truncated checkpoint')
    if not math.isfinite(s['measured_model_and_mask_work_s']) or s['measured_model_and_mask_work_s']<0:
        raise ValueError('Wrong elapsed time record')
    for r in p['trajectories']:
        if r['first_click']!=[*frame['points'][j],1] or [x['k'] for x in r['steps']]!=list(range(1,k+1)):
            raise ValueError('Wrong starting point or click sequence')
        for step in r['steps']:
            m=step['mask_idx'];t=step['decode_idx']
            if not 0<=m<p['mask_count'] or (t is not None and not 0<=t<len(p['decodes'])):
                raise ValueError('Step references a non-archived mask or decode')
            if hashlib.sha256(bits[m*stride:(m+1)*stride]).hexdigest()!=step['mask_sha256']:
                raise ValueError('Mask payload content differs from archived expected hash')
    return p,bits

def add_verified_piece(q,p,bits):
    if q.data['frame']!=p['frame'] or q.data['meta']!=p['meta']:
        raise ValueError('Joining different formal execution configurations')
    if type(q) is not MASK_FRAME:
        raise ValueError('This recovery experiment is for core mask archives, not raw-native archival')
    stride=p['mask_byte_stride'];start=len(q.data['decodes'])
    q.data['decodes'].extend(p['decodes'])
    z=[]
    for r in p['trajectories']:
        a={**r,'steps':[]}
        for s in r['steps']:
            j=s['mask_idx'];b=bits[j*stride:(j+1)*stride];h=s['mask_sha256']
            k=q.mask_ix.get(h)
            if k is None:
                k=len(q.masks);q.mask_ix[h]=k;q.masks.append(b)
            elif q.masks[k]!=b:raise ValueError('Identical digest refers to different mask bytes')
            a['steps'].append({**s,'mask_idx':k,'decode_idx':None if s['decode_idx'] is None else start+s['decode_idx']})
        z.append(a)
    q.data['trajectories'].extend(z)

def compute_one(model,gt,valid,frame,q,configs,max_k,j):
    base=(*frame['points'][j],1)
    first,first_conf,state,dt=model.step([base],reset=True,save_first=True)
    io0=calc_iou(first,gt,valid);d=q.decode(dt)
    for policy,s in configs:
        model._restore(state);h=[base];m=first;score=first_conf;reason=None
        r=trajectory.start(h,policy,s,j);trajectory.note(r,1,h,io0,m,d,score,q)
        for k in range(2,max_k+1):
            ss=correction_seed(frame,j,policy,s,k)
            t=time.perf_counter()
            if not reason:new,reason=pick_corrective(gt,m,valid,h,policy,ss)
            shift=time.perf_counter()-t;idx=None
            if not reason:
                h.append(new);m,score,_,stats=model.step(h);idx=q.decode(stats)
            trajectory.note(r,k,h,calc_iou(m,gt,valid),m,idx,score,q,reason,shift,ss)
        q.data['trajectories'].append(r)

def do_joint_checkpointed(model,image,gt,valid,frame,q,configs,max_k):
    jid=manifest_key(frame,q.data['meta'],configs,max_k)
    root=Path(os.environ['PAA_START_CHECKPOINT_HOME']).resolve(strict=True)/jid
    root.mkdir(exist_ok=True)
    q.data['timing']=model.load(image,frame['dataset'])
    read_count=0;events=[]
    for j in range(len(frame['points'])):
        path=root/f'start-{j:02d}.zip'
        if path.exists():
            read_count+=1
        else:
            if path.with_suffix('.part').exists():
                # Retain rather than overwrite any unsealed interrupted write.
                previous=path.with_suffix('.part')
                immutable=root/f'start-{j:02d}-unsealed-{time.time_ns()}.part'
                os.link(previous,immutable)
                if immutable.stat().st_size!=previous.stat().st_size or sha(immutable)!=sha(previous):
                    raise RuntimeError('Unsealed staging bytes not preserved')
                previous.rename(root/f'start-{j:02d}-saved-late-{time.time_ns()}.part')
            new=MASK_FRAME(frame,q.data['meta'])
            t=time.perf_counter()
            compute_one(model,gt,valid,frame,new,configs,max_k,j)
            seal_piece(path,new,jid,j,time.perf_counter()-t)
        data,masks=inspect_piece(path,frame,q.data['meta'],configs,max_k,jid,j)
        add_verified_piece(q,data,masks)
        events.append({'start_index':j,'archive_sha256':sha(path),
                       'seconds_original_in_piece':data['start_checkpoint']['measured_model_and_mask_work_s']})
    q.data['optional_recovery_provenance']={'format':FMT,'wrapper_sha256':sha(Path(__file__)),
        'already_sealed_start_checkpoints_reused':read_count,'per_start':events,
        'scope':'Every start follows one actual full click path per declared arm; saved paths are reused without rerunning. Existing formal archives are untouched. Wall field measures this launch including reuse I/O, not uninterrupted hardware latency.'}


def main():
    if not os.environ.get('PAA_START_CHECKPOINT_HOME'):
        raise SystemExit('Set an independently verified checkpoint destination first')
    opt = sys.argv[1:]
    try:
        model=opt[opt.index('--model')+1]
    except (ValueError,IndexError):
        raise SystemExit('Provide an explicit SimpleClick or RITM model')
    if model not in ('simpleclick','ritm'):
        raise SystemExit('This opt-in checkpoint wrapper is for joint mask-only core jobs')
    trajectory.do_isegm=do_joint_checkpointed
    trajectory.run()

if __name__=='__main__':main()
