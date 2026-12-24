"""Read-only audit of fresh CPU output and recomputation of per-step IoU."""
import sys,tempfile,io,csv,zipfile,json,hashlib
from pathlib import Path
import numpy as np
import verify_primary_case_lane as v

from paaeval.common import ARCHIVES,EXPECTED_INPUT,read_images
if not __debug__:raise RuntimeError('Use Python with assertions enabled')
rows=v.load_registry(Path('frozen_panel.json'))
models=['sam2-tiny','sam2-small','simpleclick','ritm']
out=Path('fresh_readout');out.mkdir(exist_ok=True)
H=lambda b:hashlib.sha256(b).hexdigest()
class Files:
 def read(self,name):return name.read_bytes()
def sources(m):
 base=Path('results/formal')/(m+'-cpu')
 meta=base/'run_metadata.json'
 assert base.is_dir() and meta.is_file()
 assert {str(p.relative_to(base)) for p in base.glob('*/*.zip')}==set(map(v.archive_rel,rows))
 return {v.key(r):(Files(),base/v.archive_rel(r),meta,v.sha_file(base/v.archive_rel(r)),v.sha_file(meta),'fresh') for r in rows}
def ground(r):
 with zipfile.ZipFile('inputs/'+ARCHIVES[r['dataset']]) as z:
  for a,b in [('mask','annotation'),('image','image')]:assert H(z.read(r[a]))==r[b+'_encoded_sha256']
  rgb,fg,valid=read_images(z,r)
 assert H(('%sx%s:'%tuple(r['shape'])).encode()+rgb.tobytes())==r['rgb_sha256']
 return int.from_bytes(np.packbits(fg&valid).tobytes(),'big'),int.from_bytes(np.packbits(valid).tobytes(),'big'),(fg&valid).sum()/valid.sum()
def run(m):
 src=sources(m);assert set(src)==set(map(v.key,rows))
 data=np.zeros((467,5,11,10,3));records=[]
 with tempfile.TemporaryDirectory() as td:
  am=Path(td)/'meta';ap=Path(td)/'case.zip'
  for i,r in enumerate(rows):
   key=v.key(r);z,n,meta,h,hm,origin=src[key]
   am.write_bytes(z.read(meta));ap.write_bytes(z.read(n))
   v.PYTHON_PIN=json.loads(am.read_bytes())['core']['python']
   assert v.PYTHON_PIN.startswith('3.12.')
   mh=v.check_metadata(am,m);assert hm is None or mh==hm
   assert v.check_archive(ap,r,m)==h
   g,mask,area=ground(r)
   with zipfile.ZipFile(ap) as a:q=json.loads(a.read('metrics.json'));b=a.read('mask_packbits.bin')
   stride=q['mask_byte_stride'];scores=[]
   for j in range(0,len(b),stride):
    pred=int.from_bytes(b[j:j+stride],'big')&mask
    scores.append((g&pred).bit_count()/max(1,(g|pred).bit_count()))
   mx=0
   for t in q['trajectories']:
    tm=0
    for j,s in enumerate(t['steps']):
     val=scores[s['mask_idx']];mx=max(mx,abs(val-s['iou']))
     if s['decode_idx'] is not None:
      d=q['decodes'][s['decode_idx']];tm+=d['end_to_end_batch_s']/d['batch']
     tm+=s.get('policy_s') or 0.
     data[i,t['start_index'],v.RULES.index((t['policy'],t['seed'])),j]=val,s['actual_clicks'],tm
   assert mx<=1e-12
   timing=q['timing'];setup=(timing['image_encoder_s'] or 0)+(timing['image_preprocessing_s'] or 0)
   records.append([key,m,origin,h,mh,v.PYTHON_PIN,v.SETTINGS[m][3],len(scores),mx,area,setup,timing['wall_inference_and_metrics_s']])
   if i%100==0:print(m,i,key,mx,flush=True)
 with open(out/(m+'.csv'),'w') as f:
  w=csv.writer(f);w.writerow('key model origin archive_sha256 meta_sha256 python weight_sha256 masks max_error area setup case_seconds'.split());w.writerows(records)
 np.save(out/(m+'.npy'),data)
 print('PASS',m,len(records),data.shape,flush=True)
if __name__=='__main__':
 for n,h in v.TOOLS.items():assert v.sha_file(Path('paaeval')/n)==h
 for f in set(ARCHIVES.values()):assert v.sha_file(Path('inputs')/f)==EXPECTED_INPUT['inputs/'+f]
 for m in sys.argv[1:] or models:run(m)

