from utils24 import *
import zipfile
sys.path.insert(0,str(R/'alignment_v19'))
from package19 import privacy_scan

def main():
 assert read(ROOT/'results/verification.json')['passed'];dest=R.parent/'dist/alignment-v24-release.zip';assert not dest.exists();entries={}
 with zipfile.ZipFile(R.parent/'dist/alignment-v23-release.zip') as z:
  for n in z.namelist():
   if n.startswith(('alignment_v20/','alignment_v21/','alignment_v22/','alignment_v23/')) or n in ['ATTRIBUTION.txt','NOTICE-MobileBrick-software.txt','requirements.txt']:entries[n]=z.read(n)
 # v24 validates the entire frozen dependency closure, including source and
 # canonical-template metadata omitted by older, model-only CLI packages.
 for n,h in read(ROOT/'results/frozen.json')['dependencies'].items():
  p=(R/n).resolve();assert p.is_relative_to(R.resolve());b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==h;entries[n]=b
 for p in ROOT.glob('*.py'):entries['alignment_v24/'+p.name]=p.read_bytes()
 entries['alignment_v24/protocol.json']=(ROOT/'protocol.json').read_bytes()
 for name in ['source','results']:
  for p in (ROOT/name).glob('*'):
   if p.suffix in ['.pt','.json'] and p.name not in ['selected.json','release-verification.json','isolated-release-verification.json']:entries['alignment_v24/'+name+'/'+p.name]=p.read_bytes()
 entries['REPORT-KO.md']=(R.parent/'docs/consolidation-v24.md').read_bytes();entries['LINEAGE-KO.md']=(R.parent/'docs/training-lineage-v24.md').read_bytes();entries['README.md']=b'''# Local replay and training lineage v24

    python alignment_v24/predict24.py <photo> --mesh <known-normal-target.ply>

CUDA PyTorch, OpenCV and requirements.txt are required. Inference dependencies,
trained checkpoints and upstream notices are bundled. No network download,
remote training, telemetry or upload occurs during inference.
Known target binary little-endian triangular PLY is required. This is NOT an
arbitrary product recognizer, missing-part classifier, origami-error model or
Android APK. Every output can_advance=false. No current app adapter was replaced.
v24 actually fine-tunes the visual detector backbone and retrains a region head.
Other visual models and the v23 pose head are inherited/frozen.
Read REPORT-KO.md for benefits AND regressions. The real benchmark is repeated;
the separate generated CAD tests do not establish real-photo generalization.
Raw photos/videos/meshes, camera truth, environments, caches and logs are excluded.
Historical audits and full retraining need the original project research data.
Training completion is not the same as inheritance, app registration or approval.
Preserve original checkpoints and upstream licensing. No publication performed.
'''
 for n,b in entries.items():privacy_scan(n,b);assert not any(x in ['public','cache','previews','synthetic','__pycache__','.venv'] for x in Path(n).parts)
 entries['MANIFEST-SHA256.json']=json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in entries.items()},indent=2).encode()
 with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for n,b in entries.items():
   info=zipfile.ZipInfo(n,date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o644<<16;z.writestr(info,b)
 with zipfile.ZipFile(dest) as z:assert z.testzip() is None
 dump(ROOT/'results/release-verification.json',{'path':dest.relative_to(R.parent).as_posix(),'sha256':sha(dest),'bytes':dest.stat().st_size,'members':len(entries),'raw_media_or_camera_truth':False,'known_local_identifier_matches':0,'uploads':False});print('v24 local release saved',flush=True)
if __name__=='__main__':main()
