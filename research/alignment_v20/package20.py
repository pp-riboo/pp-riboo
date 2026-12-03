"""Explicit source/model/metric allowlist, local archive only."""
from utils20 import *
import zipfile
sys.path.insert(0,str(R/'alignment_v19'))
from package19 import privacy_scan

def main():
 project=R.parent;dest=project/'dist/alignment-v20-release.zip';entries={}
 def add(p,name):assert p.is_file();assert name not in entries;entries[name]=p.read_bytes()
 for folder in ['alignment_v20','alignment_v19']:
  for p in sorted((R/folder).glob('*.py')):add(p,folder+'/'+p.name)
  for name in ['protocol.json','recipe.json']:add(R/folder/name,folder+'/'+name)
 for p in sorted((ROOT/'results').glob('*')):
  if p.suffix in ['.json','.py','.pt'] and p.name not in ['release-verification.json','isolated-release-verification.json']:add(p,'alignment_v20/results/'+p.name)
 for p in sorted((ROOT/'source').glob('*.json')):
  if p.name not in ['templates-development.json','templates-external.json','view-geometry-development.json']:add(p,'alignment_v20/source/'+p.name)
 for name in ['view.pt','detector.pt','selection-before-external.json']:add(R/'alignment_v19/results'/name,'alignment_v19/results/'+name)
 for name in ['common.py','train.py','predict.py','geometry.py','foreground_alignment.py','segment.py']:add(R/'external_v18'/name,'external_v18/'+name)
 for name in ['selection-before-external.json','pair-20261129.pt','pair-20261130.pt','pair-20261131.pt']:add(R/'external_v18/results'/name,'external_v18/results/'+name)
 for name in ['calibration_v15/results/segmentation.pt','lego_mad_v2/weights/resnet18-f37072fd.pth','lego_mad/download_subset.py']:add(R/name,name)
 add(R/'alignment_v19/source/LICENSE','NOTICE-MobileBrick-software.txt');add(project/'docs/background-view-v20.md','REPORT-KO.md')
 with zipfile.ZipFile(project/'dist/alignment-v19-release.zip') as old:attribution=old.read('ATTRIBUTION.txt')
 entries['ATTRIBUTION.txt']=attribution+b'\nDTD: Cimpoi et al., Describing Textures in the Wild, CVPR2014.\nhttps://www.robots.ox.ac.uk/~vgg/data/dtd/\nOfficial research-use texture images;94visually reviewed training backgrounds used.\nSome are graphical patterns, not actual LEGO captures. No raw textures distributed.\nNo new missing-part or origami error performance claim. Read REPORT-KO.md.\n'
 entries['README.md']=b'''# v20 local research inference

Run in a CUDA PyTorch environment with requirements.txt, from the extracted root:

    python alignment_v20/predict20.py <photo> --mesh <known-correct-target.ply>

Requires binary little-endian triangular PLY. No product identification, 6DoF pose,
defect localization or automatic approval. All outputs can_advance=false.
The development gate is not a calibrated reliability probability.
See REPORT-KO.md for separate NEW15/LEGACY18 evaluations and actual limitations.

Weights are bundled, no inference-time download/tracking/upload. All raw images,
meshes, renders, texture images, camera truth, caches, logs and environments excluded.
Data acquisition and training scripts are supplied for review, but raw-data audits
and full experiment reproduction require the separate original project datasets.
Preserve existing locks/results; start a separate version for new experiments.
Original upstream research/noncommercial and pretrained-weight terms still apply.
This is not a new unrestricted data/model redistribution license or an Android APK.
'''
 entries['requirements.txt']=b'torch==2.6.0\ntorchvision==0.21.0\nnumpy==2.2.6\nopencv-python-headless==4.12.0.88\nPillow==13.0.0\n'
 for name,b in entries.items():
  assert not any(p in ['public','cache','renders','previews','__pycache__','.venv'] for p in Path(name).parts);privacy_scan(name,b)
 entries['MANIFEST-SHA256.json']=json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in entries.items()},indent=2).encode();assert not dest.exists()
 with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for name,b in entries.items():
   info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o644<<16;z.writestr(info,b)
 with zipfile.ZipFile(dest) as z:assert z.testzip() is None
 result={'path':dest.relative_to(project).as_posix(),'bytes':dest.stat().st_size,'sha256':sha(dest),'members':len(entries),'known_local_identifier_matches':0,'checkpoint_metadata_scanned':True,'raw_media_camera_truth_environments_logs_included':False,'zip_crc_verified':True,'uploads':False};dump(ROOT/'results/release-verification.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
