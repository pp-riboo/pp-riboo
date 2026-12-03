from utils23 import *
import zipfile
sys.path.insert(0,str(R/'alignment_v19'))
from package19 import privacy_scan
def main():
 assert read(ROOT/'results/verification.json')['passed'];dest=R.parent/'dist/alignment-v23-release.zip';assert not dest.exists();entries={}
 with zipfile.ZipFile(R.parent/'dist/alignment-v22-release.zip') as z:
  for n in z.namelist():
   if n.startswith(('alignment_v20/','alignment_v21/','alignment_v22/')) or n in ['ATTRIBUTION.txt','NOTICE-MobileBrick-software.txt','requirements.txt']:entries[n]=z.read(n)
 for p in ROOT.glob('*.py'):entries['alignment_v23/'+p.name]=p.read_bytes()
 entries['alignment_v23/protocol.json']=(ROOT/'protocol.json').read_bytes()
 for name in ['source','results']:
  for p in (ROOT/name).glob('*'):
   if p.suffix in ['.pt','.json'] and p.name not in ['selected.json','release-verification.json','isolated-release-verification.json']:entries['alignment_v23/'+name+'/'+p.name]=p.read_bytes()
 entries['REPORT-KO.md']=(R.parent/'docs/proposal-support-v23.md').read_bytes();entries['README.md']=b'''# Actual proposal / whole support correction v23

    python alignment_v23/predict23.py <photo> --mesh <known-normal-target.ply>

Use CUDA PyTorch and requirements.txt. OpenCV is required. Known normal target
binary little-endian triangular PLY is required. All dependency code and weights
are bundled. Inference makes no network downloads, uploads or tracking calls.
v23 trains two small judgment heads on fixed visual features; CNN backbones and
SAM remain frozen. Do not describe this round as full backbone fine-tuning.
No automatic assembly approval: every result can_advance=false.
See REPORT-KO.md for actual tradeoffs. Benchmarks are repeated, not independent.
This is not general LEGO/origami error understanding or a device-tested AR app.
No raw source images/meshes/camera ground truth/caches/logs/environments bundled.
Full retraining needs the original project public v19-v22 data and metadata.
Retain upstream notices and frozen experiments. No publication was performed.
'''
 for n,b in entries.items():privacy_scan(n,b);assert not any(x in ['public','cache','previews','__pycache__','.venv'] for x in Path(n).parts)
 entries['MANIFEST-SHA256.json']=json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in entries.items()},indent=2).encode()
 with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for n,b in entries.items():
   info=zipfile.ZipInfo(n,date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o644<<16;z.writestr(info,b)
 with zipfile.ZipFile(dest) as z:assert z.testzip() is None
 dump(ROOT/'results/release-verification.json',{'path':dest.relative_to(R.parent).as_posix(),'sha256':sha(dest),'bytes':dest.stat().st_size,'members':len(entries),'raw_media_or_camera_truth':False,'known_local_identifier_matches':0,'uploads':False});print('v23 local release saved',flush=True)
if __name__=='__main__':main()
