"""Make a local research archive with an explicit allowlist; no uploads."""
from utils19 import *
import zipfile,io

README='''# v19 local research artifact

The independent new-object benchmark still has 0/288 successful SIFT registrations.
This is NOT a production assembly-error or AR-pose model. All outputs can_advance=false.
See REPORT-KO.md and alignment_v19/results/external-metrics.json.

Use a CUDA PyTorch environment with dependencies in requirements.txt. Tested versions
are in alignment_v19/results/runtime.json. All weights are bundled; inference does not
download weights, upload images, or use external experiment tracking.

From this archive's extracted root:

    python alignment_v19/predict19.py <photo> --mesh <known-correct-target.ply>

PLY must be binary little-endian with triangular faces. Target geometry must already
be supplied; this does not identify arbitrary products or reconstruct correct models.
Generated references stay in alignment_v19/cache/inference-geometry/<mesh-hash>/.
The development similarity gate is NOT a calibrated probability and failed on the
new-object benchmark. No precise defect localization or repair instructions are returned.

Raw public images, meshes, camera ground truth, rendered examples, environment files,
logs and caches are intentionally excluded. Local source diagnostics and dataset audits
require the original separately acquired data. Do not delete locks to repeat test-based
selection. The existing trained run must be preserved; use a separate experiment folder.
The original project is required for the audit against older dataset manifests.

Reproduction scripts and recorded split/checkpoint/source hashes are included for review.
The package is not an Android APK and has not replaced the app's approval model.
No blanket redistribution grant for upstream data or unrestricted model use is asserted.
Read ATTRIBUTION.txt and the upstream terms before publishing or other uses.
'''

def privacy_scan(name,data):
 payloads=[data]
 if name.endswith(('.pt','.pth')):
  with zipfile.ZipFile(io.BytesIO(data)) as archive:
   payloads=[archive.read(p) for p in archive.namelist() if p.endswith('.pkl')]
 for key in ['USERPROFILE','USERNAME','COMPUTERNAME']:
  value=os.environ.get(key,'')
  if not value:continue
  variants=[value,value.replace('\\','/'),value.replace('\\','\\\\'),json.dumps(value,ensure_ascii=True)[1:-1]]
  for v in variants:
   for encoding in ['utf-8','utf-16-le']:
    needle=v.encode(encoding).lower()
    assert not any(needle in b.lower() for b in payloads),'Local identifier found in allowlisted member: '+name
 for b in payloads:
  for sep in [chr(92),chr(47)]:
   prefix=('C:'+sep+'Users'+sep).encode()
   assert prefix not in b,'Absolute user path found: '+name

def main():
 setup();project=R.parent;destination=project/'dist/alignment-v19-release.zip';entries={}
 def add(path,name):
  assert path.is_file(),str(path.relative_to(project));assert name not in entries;entries[name]=path.read_bytes()
 for p in sorted(ROOT.glob('*.py')):add(p,'alignment_v19/'+p.name)
 for name in ['protocol.json','recipe.json']:add(ROOT/name,'alignment_v19/'+name)
 for p in sorted((ROOT/'results').glob('*')):
  if p.suffix in ['.json','.py','.pt'] and p.name not in ['release-verification.json','isolated-release-verification.json']:add(p,'alignment_v19/results/'+p.name)
 for name in ['selection.json','acquisition.json','research-review.json']:add(ROOT/'source'/name,'alignment_v19/source/'+name)
 add(ROOT/'source/LICENSE','NOTICE-MobileBrick-software.txt')
 add(R/'lego_mad/download_subset.py','lego_mad/download_subset.py')
 for name in ['common.py','train.py','predict.py','geometry.py','foreground_alignment.py','segment.py']:
  add(R/'external_v18'/name,'external_v18/'+name)
 for name in ['selection-before-external.json','pair-20261129.pt','pair-20261130.pt','pair-20261131.pt']:add(R/'external_v18/results'/name,'external_v18/results/'+name)
 add(R/'calibration_v15/results/segmentation.pt','calibration_v15/results/segmentation.pt');add(R/'lego_mad_v2/weights/resnet18-f37072fd.pth','lego_mad_v2/weights/resnet18-f37072fd.pth');add(project/'docs/alignment-v19.md','REPORT-KO.md')
 entries['README.md']=README.encode();entries['requirements.txt']=b'torch==2.6.0\ntorchvision==0.21.0\nnumpy==2.2.6\nopencv-python-headless==4.12.0.88\nPillow==13.0.0\n'
 entries['ATTRIBUTION.txt']=('''MobileBrick: Kejie Li et al., Active Vision Laboratory, CVPR 2023.
https://github.com/ActiveVisionLab/MobileBrick
https://code.active.vision/MobileBrick/
Official March2023 public dataset used for local research object-mask/view training.
Changes: frame subset, object cropping, grayscale geometry templates, supervised fine-tuning.
MIT notice refers to repository software; a separate unrestricted data redistribution grant
was not established. No raw photographs, meshes or rendered derivatives are in this archive.
MobileBrick has no verified missing-part/incorrect-fold labels; no such accuracy claim.
Initial foreground weights originate from the project's MAD-Real research series.
MAD-Real upstream data terms: CC BY-NC-SA 4.0, research/noncommercial context.
Do not treat this archive as a grant overriding any applicable upstream terms.

'''+(R/'external_v18/cache/release-check/ATTRIBUTION.txt').read_text(encoding='utf-8')).encode()
 for name,data in entries.items():
  assert not any(part in ['public','cache','.venv','__pycache__','renders','previews'] for part in Path(name).parts);privacy_scan(name,data)
 manifest={name:hashlib.sha256(data).hexdigest() for name,data in entries.items()};entries['MANIFEST-SHA256.json']=json.dumps(manifest,indent=2).encode()
 assert not destination.exists(),'Existing release preserved; review before replacing.'
 with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
  for name,data in entries.items():
   info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o644<<16;archive.writestr(info,data)
 with zipfile.ZipFile(destination) as archive:assert archive.testzip() is None
 result={'path':destination.relative_to(project).as_posix(),'bytes':destination.stat().st_size,'sha256':sha(destination),'members':len(entries),'known_local_identifier_matches':0,'checkpoint_metadata_scanned':True,'original_photos_meshes_renders_logs_environments_included':False,'zip_crc_verified':True,'uploads':False};dump(ROOT/'results/release-verification.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
