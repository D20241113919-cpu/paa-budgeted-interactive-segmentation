"""Private exact mask/metrics projections of separately retained signed-off archives.

A projection is not a native archive, proof of authority, a new experiment,
or permission to move private coordinates to any service. By default the
analysis entry point refuses these unless an independently checked receipt
explicitly matches both source and projection identities.
"""
from __future__ import annotations
import argparse,hashlib,json,os,tempfile,zipfile
from pathlib import Path
from .atomic_native_seal import seal_no_replace
from .common import sha

FORMAT='PAA_private_analysis_projection_v1'
RECEIPTS='PAA_verified_projection_receipts_v1'
CONTROL='analysis_projection.json'
FILES={'metrics.json','mask_packbits.bin',CONTROL}
BLOCK=2**20

def write_json(x):
    return json.dumps(x,allow_nan=False,sort_keys=True,separators=(',',':')).encode()

def archive_identity(record):
    f,m=record['frame'],record['meta']
    return [m['model'],m['device'],f['dataset'],f['id'],m['manifest_sha256']]

def mask_read(z):
    with z.open('mask_packbits.bin') as f:
        h=hashlib.sha256();n=0
        for b in iter(lambda:f.read(BLOCK),b''):
            h.update(b);n+=len(b)
    return h.hexdigest(),n

def file_state(p):
    s=p.stat(follow_symlinks=False)
    return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)

def create(source,target):
    """Local only, after owner-approved source/destination check. No transfer."""
    from scripts.private_shard_transfer import crc
    if source.is_symlink() or not source.is_file() or source.suffix!='.zip' or target.suffix!='.zip':
        raise ValueError('The original must be a sealed actual ZIP and the projection must use a distinct ZIP path.')
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    state=file_state(source)
    raw=crc(source,verify_native=True)
    if raw.get('verified_receiving_native_unique_views',0)<=0:
        raise ValueError('Expected true native output in the original source archive.')
    if raw.get(CONTROL):raise ValueError('Never create a projection of another projection.')
    ref=sha(source)
    folder=target.parent.resolve(strict=True)
    temp=tempfile.NamedTemporaryFile(dir=folder,prefix='analysis_projection_',suffix='.part',delete=False)
    stage=Path(temp.name);temp.close()
    with zipfile.ZipFile(source) as z, zipfile.ZipFile(stage,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as w:
        metrics=z.read('metrics.json')
        w.writestr('metrics.json',metrics)
        d=hashlib.sha256()
        n=0
        with z.open('mask_packbits.bin') as a,w.open('mask_packbits.bin','w',force_zip64=True) as b:
            for piece in iter(lambda:a.read(BLOCK),b''):
                d.update(piece);n+=len(piece);b.write(piece)
        if n!=raw['mask_count']*raw['mask_byte_stride'] or state!=file_state(source):
            raise ValueError('The archive changed before exact prediction projection was sealed.')
        q=dict(format=FORMAT,original_archive_sha256=ref,original_archive_size_bytes=state[2],
               identity=archive_identity(raw),exact_metrics_sha256=hashlib.sha256(metrics).hexdigest(),
               exact_mask_sha256=d.hexdigest(),mask_member_bytes=n,
               original_verified_native_unique_views=raw['verified_receiving_native_unique_views'],
               original_verified_total_native_views=raw['verified_receiving_native_total_views'],
               origin_run_metadata_sha256=raw.get('archive_resource_provenance',{}).get('verified_against_run_settings_sha256'),
               scope='Author-private analytic copy only. All original native tensors remain solely in the verified source archive.')
        w.writestr(CONTROL,write_json(q))
    seal_no_replace(stage,target)
    vv={'projected_archive_sha256':sha(target),**q}
    with zipfile.ZipFile(target) as z:
        accept(target,z,{vv['projected_archive_sha256']:vv})
    return vv

def receipt_index(receipt_manifest):
    if receipt_manifest is None:return {}
    j=json.loads(receipt_manifest.read_text())
    if j.get('format')!=RECEIPTS or not isinstance(j.get('records'),list):
        raise ValueError('Unknown verified private projection receipt format.')
    by={}
    logical_cases=set()
    for r in j['records']:
        key=r.get('projected_archive_sha256')
        ident=r.get('identity')
        if (not isinstance(key,str) or len(key)!=64 or key in by or
                not isinstance(ident,list) or tuple(ident) in logical_cases or
                r.get('origin_and_case_verified_by_coordinator') is not True or
                not isinstance(r.get('coordination_record'),str) or not r['coordination_record'].strip()):
            raise ValueError('Duplicate, invalid, or not independently verified projection receipt.')
        by[key]=r
        logical_cases.add(tuple(ident))
    return by

def accept(projected,z,allowed):
    current=sha(projected)
    bound=allowed.get(current)
    if bound is None:
        raise ValueError('No independently verified receipt for this private analysis projection.')
    names=z.namelist()
    if len(set(names))!=len(names) or set(names)!=FILES or z.testzip() is not None:
        raise ValueError('The projected members are duplicated, altered, or incomplete.')
    control=json.loads(z.read(CONTROL))
    for k in ('format','identity','original_archive_sha256','exact_metrics_sha256','exact_mask_sha256',
              'mask_member_bytes','origin_run_metadata_sha256','original_verified_total_native_views'):
        if control.get(k)!=bound.get(k):
            raise ValueError('The source and coordinator-authorized receipt disagree on '+k)
    if control.get('format')!=FORMAT or not control.get('original_verified_total_native_views'):
        raise ValueError('The original measured archive was not verified or has unknown schema.')
    metrics=z.read('metrics.json')
    q=json.loads(metrics)
    if (control['identity']!=archive_identity(q) or hashlib.sha256(metrics).hexdigest()!=control['exact_metrics_sha256']
            or mask_read(z)!=(control['exact_mask_sha256'],control['mask_member_bytes'])):
        raise ValueError('Projected bytes differ from the checksummed original.')
    return q,control['original_archive_sha256']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('projection',type=Path)
    p.add_argument('receipt',type=Path)
    a=p.parse_args()
    if a.receipt.exists() or a.receipt.is_symlink():raise FileExistsError(a.receipt)
    r=create(a.source,a.projection)
    # This local report does not authorize future merge. After independent
    # custody, ownership, no-overlap and numerical checks the coordinator may
    # add the explicitly required receipt fields in a new authorized manifest.
    r['origin_and_case_verified_by_coordinator']=False
    with a.receipt.open('x') as f:f.write(json.dumps(r,allow_nan=False,indent=2)+'\n')
    print('Source verified locally; no analytic role or transfer assigned.',flush=True)

if __name__=='__main__':main()
