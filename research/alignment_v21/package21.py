from utils21 import *
import zipfile
sys.path.insert(0,str(R/'alignment_v19'))
from package19 import privacy_scan
def main():
 assert read(ROOT/'results/verification.json')['passed'];dest=R.parent/'dist/alignment-v21-release.zip';assert not dest.exists();entries={}
 def add(p,name):entries[name]=p.read_bytes()
 for p in ROOT.glob('*.py'):add(p,'alignment_v21/'+p.name)
 add(ROOT/'protocol.json','alignment_v21/protocol.json')
 for folder in ['source','results']:
  for p in (ROOT/folder).glob('*'):
   if p.suffix in ['.json','.pt'] and p.name not in ['release-verification.json','isolated-release-verification.json','development-smoke.json']:add(p,'alignment_v21/'+folder+'/'+p.name)
 for name in ['utils20.py','view20.py','detector20.py','pipeline20.py','render20.py']:add(OLD/name,'alignment_v20/'+name)
 for name in ['view.pt','detector.pt','selection-before-external.json']:add(OLD/'results'/name,'alignment_v20/results/'+name)
 add(R.parent/'docs/local-correspondence-v21.md','REPORT-KO.md')
 with zipfile.ZipFile(R.parent/'dist/alignment-v20-release.zip') as z:
  for n in ['ATTRIBUTION.txt','NOTICE-MobileBrick-software.txt','requirements.txt']:entries[n]=z.read(n)
 entries['ATTRIBUTION.txt']+=b'\nv21: additional official MobileBrick gt_depth supervision on existing training/development objects.\nNo raw depth/photos/meshes/renders included. GigaPose and PicoPose are method references,\nnot imported implementations/checkpoints and not claimed reproductions.\n'
 entries['README.md']=b'''# v21 local research artifact

From extracted root in a CUDA PyTorch environment (requirements.txt):

    python alignment_v21/predict21.py <photo> --mesh <normal-target.ply>

Requires binary little-endian triangular PLY. RGB plus known normal geometry only.
No inference downloads, uploads or experiment tracking. All three weights bundled.
Camera focal is an approximation from training metadata, not calibrated for your camera.
Read REPORT-KO.md: accepted RANSAC is not verified correct alignment. Every result
can_advance=false; this is not missing-part/origami diagnosis or a validated Android app.
Repeated benchmarks only, no fresh independent test/generalization guarantee.

Raw public images/depth/meshes/renders/camera GT, logs and environments are excluded.
Training and audit code are provided for review; full reproduction requires original
project v19/v20 datasets and dependencies. Do not remove locks to tune against test.
Fresh prepare21 already smooths renders; do not rerun initial cache migration.
Keep upstream pretrained and research/noncommercial restrictions in ATTRIBUTION.txt.
No upload/publication was performed.
'''
 for name,data in entries.items():
  assert not any(p in ['public','cache','renders','previews','__pycache__','.venv'] for p in Path(name).parts);privacy_scan(name,data)
 entries['MANIFEST-SHA256.json']=json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in entries.items()},indent=2).encode()
 with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for n,b in entries.items():
   info=zipfile.ZipInfo(n,date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o644<<16;z.writestr(info,b)
 with zipfile.ZipFile(dest) as z:assert z.testzip() is None
 dump(ROOT/'results/release-verification.json',{'path':dest.relative_to(R.parent).as_posix(),'bytes':dest.stat().st_size,'sha256':sha(dest),'members':len(entries),'known_local_identifier_matches':0,'raw_media_and_camera_gt_included':False,'checkpoint_metadata_scanned':True,'zip_crc_passed':True,'uploads':False});print('Local archive created',dest.name,dest.stat().st_size,flush=True)
if __name__=='__main__':main()
