from utils22 import *
import zipfile
sys.path.insert(0,str(R/'alignment_v19'))
from package19 import privacy_scan
def main():
 assert read(ROOT/'results/verification.json')['passed'];dest=R.parent/'dist/alignment-v22-release.zip';assert not dest.exists();entries={}
 with zipfile.ZipFile(R.parent/'dist/alignment-v21-release.zip') as z:
  for n in z.namelist():
   if n.startswith(('alignment_v20/','alignment_v21/')) or n in ['ATTRIBUTION.txt','NOTICE-MobileBrick-software.txt','requirements.txt']:entries[n]=z.read(n)
 def add(p,name):entries[name]=p.read_bytes()
 for p in ROOT.glob('*.py'):add(p,'alignment_v22/'+p.name)
 add(ROOT/'protocol.json','alignment_v22/protocol.json')
 for folder in ['source','results']:
  for p in (ROOT/folder).glob('*'):
   if p.suffix in ['.json','.pt'] and p.name not in ['release-verification.json','isolated-release-verification.json','interim-development-smoke.json','development-records.json','selection-development.json']:add(p,'alignment_v22/'+folder+'/'+p.name)
 for p in (ROOT/'vendor').rglob('*'):
  if p.is_file() and (p.suffix=='.py' or p.name=='LICENSE'):add(p,'alignment_v22/'+p.relative_to(ROOT).as_posix())
 add(ROOT/'weights/sam_vit_b_01ec64.pth','alignment_v22/weights/sam_vit_b_01ec64.pth');add(R.parent/'docs/target-whole-shape-v22.md','REPORT-KO.md');entries['ATTRIBUTION.txt']+=b'\nv22 uses frozen official Segment Anything ViT-B, Meta Platforms Inc.\nhttps://github.com/facebookresearch/segment-anything\nApache License 2.0 preserved at alignment_v22/vendor/LICENSE and code headers.\nCNOS is a method reference, not an imported CNOS/DINOv2 model.\nAdditional MobileBrick frames are from existing capture sequences.\nNo real assembly-error performance claim.\n'
 entries['README.md']=b'''# v22 target-conditioned region / whole-shape verification research

From this extracted root using CUDA PyTorch and requirements.txt:

    python alignment_v22/predict22.py <photo> --mesh <known-normal-target.ply>

Binary little-endian triangular PLY required. Official SAM weights and project CNN
weights are bundled; inference has no downloads, external tracking or uploads.
SAM is frozen, not trained here. Two project vision CNNs were fine-tuned locally.
Known normal geometry is required; this is not arbitrary product identification,
missing-part/origami diagnosis, reliable automatic approval or a device-tested AR app.
Every result can_advance=false. Both acceptance precision and correct-accept recall
are in REPORT-KO.md. Benchmarks are repeated, not fresh independent evaluation.
Overall improvement FAILED on complex products: fewer false accepts, but worse
target regions and fewer accurate accepted poses. Do not replace v21 with this model.
The report includes post-score failure diagnosis, not test-fitted retraining.

The source/data acquisition/training scripts are provided for review. Full training
reproduction needs the original project v19-v21 public datasets and metadata.
No raw source photos, camera truth, meshes, caches, logs or environments are bundled.
Keep frozen locks and prior experiments; use a separate version for new experiments.
Respect upstream data/weight terms in ATTRIBUTION.txt and the SAM Apache2 notice.
No publication/upload was performed.
'''
 for n,b in entries.items():
  assert not any(x in ['public','cache','previews','renders','__pycache__','.venv'] for x in Path(n).parts);privacy_scan(n,b)
 entries['MANIFEST-SHA256.json']=json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in entries.items()},indent=2).encode()
 with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for n,b in entries.items():
   info=zipfile.ZipInfo(n,date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o644<<16;z.writestr(info,b)
 with zipfile.ZipFile(dest) as z:assert z.testzip() is None
 dump(ROOT/'results/release-verification.json',{'path':dest.relative_to(R.parent).as_posix(),'bytes':dest.stat().st_size,'sha256':sha(dest),'members':len(entries),'known_local_identifier_matches':0,'raw_media_and_camera_gt_included':False,'checkpoint_metadata_scanned':True,'zip_crc_passed':True,'uploads':False});print('Local release created',dest.stat().st_size,flush=True)
if __name__=='__main__':main()
