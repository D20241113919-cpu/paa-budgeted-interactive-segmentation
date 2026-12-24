"""Generate a small, coordinate-free notebook from project protocol settings."""
import ast,json
from pathlib import Path
def cell(kind,txt):
    node={"cell_type":kind,"metadata":{},"source":[line+"\n" for line in txt.strip().splitlines()]}
    if kind=="code":
        ast.parse(txt.strip())
        node.update({"execution_count":None,"outputs":[]})
    return node
intro="""# Rebuild the PAA matched CUDA timing panel
This starter contains analysis code instructions, not datasets, model weights, human click coordinates, manuscript files, private results, or credentials. Use an explicitly assigned CUDA runtime or a local trusted equivalent. No subscription is required by this notebook, and an actual GPU must be available before any GPU numbers can be reported.

Use the separately prepared code-only candidate or author-approved later source release. The original public providers retain the input files. This notebook saves each measured image and permits an identical compatible run to resume from a verified JSON checkpoint. It does not mount personal storage or share results on its own."""
run="""from pathlib import Path
from hashlib import file_digest
from io import BytesIO
import os, subprocess, sys, zipfile
from google.colab import files
CODE_ROOT = Path('/content/paa-rebuild')
ZIP_PATH = Path('/content/PAA_GitHub_Code_Candidate_Working.zip')
# Upload only the code-only release ZIP (not the private checkpoint bundle).
if not ZIP_PATH.exists():
    print('Choose the approximately 200 kB rights-filtered code-only ZIP')
    uploaded = files.upload()
    assert len(uploaded) == 1
    source = next(iter(uploaded.values()))
else:
    source = ZIP_PATH.read_bytes()
assert len(source) <= 8 * 1024**2, 'This is not the code-only package'
if not CODE_ROOT.exists():
    with zipfile.ZipFile(BytesIO(source)) as z:
        names = set(z.namelist())
        assert z.testzip() is None and {'CODE_SHA256.txt','scripts/reproduce.sh','data_manifests/timing_panel.recipe.json'} <= names
        for n in names:
            p = Path(n)
            assert not p.is_absolute() and '..' not in p.parts and not n.startswith(('inputs/','weights/'))
        z.extractall(CODE_ROOT)
for ln in (CODE_ROOT/'CODE_SHA256.txt').read_text().splitlines():
    digest, path = ln.split('  ',1)
    with (CODE_ROOT/path).open('rb') as f:
        assert file_digest(f,'sha256').hexdigest()==digest, path
os.chdir(CODE_ROOT)
print('Candidate project code verified. No sample data were uploaded.')"""
restore="""import torch, os, subprocess, sys
assert torch.cuda.is_available(), 'No CUDA device in this runtime. Do not label CPU results as GPU.'
print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],check=True)
subprocess.check_call([sys.executable,'-m','pip','install','transformers==4.57.3','safetensors>=0.5,<1','numpy>=1.24,<3','scipy>=1.10,<2','pillow>=10,<15'])
env=dict(os.environ,PAA_PYTHON=sys.executable,PAA_RESTORE_COMPONENTS='sam',PYTHONDONTWRITEBYTECODE='1')
subprocess.check_call(['bash','scripts/restore_public.sh'],env=env)
subprocess.check_call([sys.executable,'-m','paaeval.reconstruct_registry','rebuild','data_manifests/timing_panel.recipe.json','data_manifests/timing_panel.json'],env=env)"""
time="""MODEL = 'sam2-tiny' # Change explicitly to sam2-small for the matched second checkpoint.
assert MODEL in {'sam2-tiny','sam2-small'}
OUTPUT=Path(f'results/timing/{MODEL}-cuda-matched.json')
subprocess.check_call([sys.executable,'-m','paaeval.timing','--device','cuda','--model',MODEL,'--manifest','data_manifests/timing_panel.json','--repeats','2','--threads','3','--policy','P1','--output',str(OUTPUT)])
import json
d = json.loads(OUTPUT.read_text())
assert len(d['rows']) == 30
with OUTPUT.open('rb') as f:
    print('Verified profile bytes:',OUTPUT.stat().st_size,'SHA-256:',file_digest(f,'sha256').hexdigest())"""
export="""# Optional user-initiated download: this is no write to another service.
# files.download(str(OUTPUT))
# Verify the saved original file's checksum at the receiving computer.
print('Keep the original raw timing file and its checksum before the runtime disconnects.')"""
policies="""## Full experiment and native results
This starter validates the SAM CUDA timing entry point. Independent full checks of SimpleClick, RITM, FocalClick, P4, or TETRIS use their documented frozen revisions and isolated dependency stacks. Some require supported PyTorch and MMCV versions; do not claim they ran merely because this notebook worked. Confirm enough private persistent storage before a native run; a Colab temporary path is not an archive. Review the project license and upstream dataset restrictions before releasing any derived records."""
q={"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
     "language_info":{"name":"python","version":"3.x"}},"cells":[cell("markdown",intro),cell("code",run),cell("code",restore),cell("code",time),cell("code",export),cell("markdown",policies)]}
for i,c in enumerate(q["cells"]):c["id"]=f"paa-public-{i}"
Path("notebooks/PAA_Public_Source_Colab_Starter.ipynb").write_text(json.dumps(q,indent=2)+"\n")
print("Verified notebook cell syntax; rights-filtered code starter, no new CUDA run.")
