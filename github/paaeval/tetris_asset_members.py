"""Independent content checks for an approved TETRIS input shard rewrap.

Repacking the same three exact prepared members can change ZIP timestamps.
This option certifies exact enclosed content, not an unchanged legacy ZIP.
"""
from __future__ import annotations
import argparse,hashlib,json,zipfile
from pathlib import Path
from .common import atomic_json,sha

FORMAT='PAA_TETRIS_prepared_members_v1'
FRAME_KEYS=('dataset','source','id','image','mask','points','shape','source_split',
            'gt_area','historical','image_encoded_sha256','annotation_encoded_sha256','rgb_sha256')

def members(z,key):
    old=json.loads(z.read('metadata.json'))
    exact={k:old[k] for k in FRAME_KEYS}
    if exact['dataset']!='tetris' or exact['id']!=key or exact['source']!=key:
        raise ValueError('Unexpected original case identity in prepared input shard.')
    image=exact['image'];mask=exact['mask']
    if set(z.namelist())!={image,mask,'metadata.json'} or len(z.namelist())!=3:
        raise ValueError('Prepared input shard has duplicate or extra members.')
    def member_sha(name):
        with z.open(name) as f:return hashlib.file_digest(f,'sha256').hexdigest()
    payload={'case':key,'canonical_registry_row_sha256':hashlib.sha256(
        json.dumps(exact,allow_nan=False,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
             'evaluated_encoded_image_SHA256':member_sha(image),'evaluated_encoded_mask_SHA256':member_sha(mask),
             'evaluated_rgb_SHA256':exact['rgb_sha256']}
    return payload

def promote(folder,original_archive_ledger,proof):
    if proof.exists() or proof.is_symlink():raise FileExistsError(proof)
    old=json.loads(original_archive_ledger.read_text())
    states={item['opaque_id']:item for item in old['rows']}
    if len(states)!=120 or old['total_inputs_verified']!=120:
        raise ValueError('Expected the already independently verified complete input panel.')
    rows=[]
    for case,r in sorted(states.items()):
        f=folder/(case+'.zip')
        if f.is_symlink() or sha(f)!=r['file_sha256']:
            raise ValueError('This is not the exact original verified source shard.')
        with zipfile.ZipFile(f) as z:
            q=members(z,case)
        if q['evaluated_rgb_SHA256']!=r['rgb_sha256']:raise ValueError('Original evaluated bytes are inconsistent.')
        rows.append(q)
    meta=dict(format=FORMAT,known_canonical_registry_sha256=old['manifest_sha256'],
              existing_original_independent_ledger_sha256=sha(original_archive_ledger),
              author_only=True,complete_member_receipts=rows,
              scope='No pixels, masks, original data filenames, source attributes, or click coordinates are published by this hash-only check.')
    atomic_json(proof,meta)
    return meta

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--original-archive-ledger',type=Path,required=True)
    p.add_argument('--private-output',type=Path,required=True)
    a=p.parse_args();r=promote(a.folder,a.original_archive_ledger,a.private_output)
    print('Exact assessed content for',len(r['complete_member_receipts']),'already verified existing assets; no copied images or masks.')

if __name__=='__main__':main()
