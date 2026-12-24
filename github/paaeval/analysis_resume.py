"""Atomic analytical case receipts for the complete frozen primary inputs."""
from __future__ import annotations
import fcntl,hashlib,json
from pathlib import Path
from .common import atomic_json,sha

SCHEMA='paa-complete-input-analysis-cases-v1'
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()

def lock_settings(*,manifest_sha256,inventory,models,draws,bootstrap,toolchain):
    return dict(schema=SCHEMA,manifest_sha256=manifest_sha256,
                scientific_input_checksum_set_sha256=digest(sorted(inventory)),
                model_set_order=list(models),draws=draws,bootstrap=bootstrap,derived_toolchain=toolchain)

class AnalysisCases:
    def __init__(self,output,settings):
        self.root=Path(output)/'analysis_checkpoints'
        self.settings=settings; self.signature=digest(settings)
        self._lock=None
    def __enter__(self):
        self.root.mkdir(parents=True,exist_ok=True)
        self._lock=(self.root/'active-analysis.lock').open('a')
        try:
            fcntl.flock(self._lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            q=self.root/'settings.json'
            if q.exists():
                if json.loads(q.read_text())!=self.settings:
                    raise RuntimeError('Prior analytical checkpoint has different inputs/configuration; keep it and use a new output directory.')
            else:
                if any(self.root.glob('case-*.json')):
                    raise RuntimeError('Partial analytical records exist without a verified settings receipt.')
                atomic_json(q,self.settings)
        except Exception:
            self._lock.close();raise
        return self
    def __exit__(self,*_):
        self._lock.close()
    @staticmethod
    def key(d,modelset,policy,k):
        return [d,list(modelset),policy,int(k)]
    def location(self,key):
        return self.root/f'case-{digest(key)[:24]}.json'
    def _validate(self,key,desc,comparisons):
        if [desc['target'],list(desc['model_set']),desc['policy'],desc['round']]!=key:
            raise ValueError('Analytical descriptive receipt identifies another frozen case')
        H=int(desc['stratum_count'])
        if H<1 or sorted(x['budget'] for x in comparisons)!=[H*2,H*3,H*5]:
            raise ValueError('Analytical receipt missing planned budget comparisons')
        for x in comparisons:
            if [x['target'],list(x['model_set']),x['policy'],x['clicks']]!=key:
                raise ValueError('Analytical comparison receipt identifies another frozen case')
    def get(self,key):
        p=self.location(key)
        if not p.exists():return None
        obj=json.loads(p.read_text())
        data=obj['data']
        if obj['settings_sha256']!=self.signature or obj['data_sha256']!=digest(data) or obj['case']!=key:
            raise ValueError('Checkpoint content/analysis-case mismatch; preserve the file.')
        self._validate(key,data['descriptive'],data['comparisons'])
        return data
    def put(self,key,desc,comparisons):
        self._validate(key,desc,comparisons)
        p=self.location(key)
        if p.exists():raise FileExistsError('Keep the earlier sealed analytical receipt.')
        d=dict(descriptive=desc,comparisons=comparisons)
        atomic_json(p,dict(settings_sha256=self.signature,data_sha256=digest(d),case=key,data=d))
    def control_receipt(self):
        return dict(settings_sha256=self.signature,
                    sealed_case_receipts=len(list(self.root.glob('case-*.json'))),
                    settings_file_sha256=sha(self.root/'settings.json'))
