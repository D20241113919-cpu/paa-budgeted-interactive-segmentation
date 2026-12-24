"""Rebuild the exact frozen optional TETRIS registry from approved input shards.

Reads no original filenames or demographic crosswalk and makes no web request.
The decoded-source shape inventory is a separate author-only provenance record,
not a change to the frozen registry used by model runs.
"""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import argparse,hashlib,json,re,zipfile
from .atomic_native_seal import seal_no_replace
from .common import seed,sha
from .tetris_asset_members import FORMAT as MEMBER_FORMAT,members

ROW_FIELDS=('dataset','source','id','image','mask','points','shape','source_split',
            'gt_area','historical','image_encoded_sha256','annotation_encoded_sha256','rgb_sha256')
DECODED=re.compile(r'^DECODED \d+ ([0-9a-f]{20}) shape \((\d+), (\d+)\)$',re.M)
SPLIT='RClicks TETRIS val, training-listed frames excluded'
HEADER=dict(source_zip_bytes=6809018368,source_zip_validator=None,ids_are_opaque=True,
            population='Published validation split only; one randomly hash-ranked eligible target per photo and first fixed number of photos. No validation image used to choose conclusions.',
            num_candidates_paired=500,excluded_before_model_for_start_eligibility=0)

def rebuild(folder,checked_asset_ledger,recorded_logs,verified_content_certificate=None):
    audited=json.loads(checked_asset_ledger.read_text())
    if audited['total_inputs_verified']!=120:
        raise ValueError('Exact 120-case verification receipt required.')
    allowed={x['opaque_id']:x for x in audited['rows']}
    if len(allowed)!=120 or any(not re.fullmatch('[0-9a-f]{20}',k) for k in allowed):
        raise ValueError('Expected 120 distinct anonymized inputs.')
    content=None
    if verified_content_certificate is not None:
        content_path,expected_proof=verified_content_certificate
        if sha(content_path)!=expected_proof:
            raise ValueError('The separate authoritative member certificate digest did not match.')
        p=json.loads(content_path.read_text())
        if (p.get('format')!=MEMBER_FORMAT or p.get('known_canonical_registry_sha256')!=audited['manifest_sha256']
                or p.get('existing_original_independent_ledger_sha256')!=sha(checked_asset_ledger)):
            raise ValueError('The author-verified member certificate does not bind the original study panel.')
        content={x['case']:x for x in p['complete_member_receipts']}
        if len(content)!=120 or set(content)!=set(allowed):
            raise ValueError('Wrong or duplicate verified optional input case sets.')
    n_rewrapped=0
    native_shapes=defaultdict(set)
    for log in recorded_logs:
        for i,h,w in DECODED.findall(log.read_text()):
            if i in allowed:native_shapes[i].add((int(h),int(w)))
    rows=[]
    secondary={}
    for i,validation in sorted(allowed.items()):
        f=folder/(i+'.zip')
        if f.is_symlink() or not f.is_file():
            raise ValueError('Unexpected missing or aliased input shard '+i)
        original_archive_sha_ok=sha(f)==validation['file_sha256']
        if not original_archive_sha_ok and content is None:
            raise ValueError('Frozen input-shard bytes differ from independently verified receipt '+i)
        with zipfile.ZipFile(f) as z:
            if not original_archive_sha_ok:
                if members(z,i)!=content[i]:
                    raise ValueError('Rewrapped ZIP differs in an actual image, mask, or frozen registry record '+i)
                n_rewrapped+=1
            flat=json.loads(z.read('metadata.json'))
            row={k:flat[k] for k in ROW_FIELDS}
            if row['id']!=i or row['source']!=i or row['dataset']!='tetris' or row['source_split']!=SPLIT:
                raise ValueError('Invalid expected source split or case identity')
            if row['rgb_sha256']!=validation['rgb_sha256']:
                raise ValueError('Invalid evaluated image pixel digest')
            if len(row['points'])!=5 or len({tuple(x) for x in row['points']})!=5 or max(row['shape'])>2048:
                raise ValueError('Wrong frozen click/shape constraints')
            if not all(n in z.namelist() for n in (row['image'],row['mask'])):
                raise ValueError('Missing checked input member')
            with z.open(row['image']) as stream:
                image_sha=hashlib.file_digest(stream,'sha256').hexdigest()
            if 'native_image_shape' in flat:native_shapes[i].add(tuple(flat['native_image_shape']))
            a=native_shapes[i]
            if len(a)>1:raise ValueError('Recovered decoded resolutions disagree, keep both identities unresolved.')
            baseline=list(next(iter(a))) if a else None
            was_transformed=image_sha!=row['image_encoded_sha256']
            if baseline is not None and ((baseline!=row['shape'])!=was_transformed):
                raise ValueError('Archived source and evaluated geometry disagree with recorded resize proof.')
            secondary[i]=dict(opaque_case=i,evaluated_shape=row['shape'],native_image_shape=baseline,
                              exact_native_shape_observed=baseline is not None,
                              input_rgb_reencoded_by_declared_resize=was_transformed,
                              resized_or_reencoded_evidence='Compared saved evaluated image member SHA with recorded original encoded source SHA.')
            rows.append(row)
    rows.sort(key=lambda x:(x['gt_area'],seed('tetris-area-tie',x['id'])))
    for n,q in enumerate(rows):q['stratum']=f'tetris-area-{n//3:03d}'
    record=dict(schema='paa-tetris-validation-v1',records=rows,**HEADER)
    blob=(json.dumps(record,allow_nan=False,separators=(',',':'))+'\n').encode()
    if hashlib.sha256(blob).hexdigest()!=audited['manifest_sha256']:
        raise ValueError('Rebuilt exact registry does not match the locked observed original digest.')
    source=dict(scope='Exact original 120-case optional registry rebuild from saved verified assets, not inference or a fresh source acquisition.',
                expected_exact_original_manifest_sha256=audited['manifest_sha256'],
                verified_input_asset_ledger_sha256=sha(checked_asset_ledger),
                immutable_registry_byte_count=len(blob),tetris_case_count=len(rows),
                exact_content_rewrap_checks=n_rewrapped,
                exact_source_native_shapes_known=sum(s['exact_native_shape_observed'] for s in secondary.values()),
                evaluated_reencoded_members=sum(s['input_rgb_reencoded_by_declared_resize'] for s in secondary.values()),
                author_only_rows=list(secondary.values()))
    return blob,source

def write_no_replace(p,b):
    if p.exists() or p.is_symlink():raise FileExistsError('Refuse to overwrite exact frozen manifests or proof.')
    with p.open('xb') as f:f.write(b)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--input-ledger',type=Path,required=True)
    p.add_argument('--new-rebuilt-registry',type=Path,required=True)
    p.add_argument('--private-provenance',type=Path,required=True)
    p.add_argument('--decoded-logs',type=Path,nargs='*',default=[])
    p.add_argument('--author-verified-member-certificate',type=Path)
    p.add_argument('--author-verified-member-certificate-sha256')
    a=p.parse_args()
    if bool(a.author_verified_member_certificate)!=bool(a.author_verified_member_certificate_sha256):
        raise ValueError('Both the separate member certificate and its known exact hash are required.')
    for out in (a.new_rebuilt_registry,a.private_provenance):
        if out.exists() or out.is_symlink():raise FileExistsError('Keep existing originals.')
    content=(a.author_verified_member_certificate,a.author_verified_member_certificate_sha256) if a.author_verified_member_certificate else None
    data,meta=rebuild(a.assets,a.input_ledger,a.decoded_logs,content)
    write_no_replace(a.new_rebuilt_registry,data)
    write_no_replace(a.private_provenance,(json.dumps(meta,allow_nan=False,indent=2)+'\n').encode())
    print('EXACT registry:',meta['tetris_case_count'],meta['expected_exact_original_manifest_sha256'],
          'original-size proven:',meta['exact_source_native_shapes_known'],
          'resized and reencoded:',meta['evaluated_reencoded_members'],flush=True)

if __name__=='__main__':main()
