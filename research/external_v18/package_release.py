"""Create local shareable artifact excluding public raw images, caches and user metadata."""
from train import *
import zipfile,os

def main():
 project=R.parent;out=project/'dist/external-v18-release.zip';assert not out.exists();entries={}
 for p in ROOT.glob('*.py'):entries[p.name]=p
 for name in ['protocol.json','protocol-amendment.json','records.json','support.json']:entries[name]=ROOT/name
 for p in (ROOT/'results').glob('*'):
  if p.suffix in ['.pt','.json','.py']:entries['results/'+p.name]=p
 for name in ['lad-acquisition.json','pixie-acquisition.json','pixie-selection.json','render-manifest.json']:entries['source/'+name]=ROOT/'source'/name
 entries['assets/resnet18-f37072fd.pth']=R/'lego_mad_v2/weights/resnet18-f37072fd.pth';entries['assets/segmentation.pt']=R/'calibration_v15/results/segmentation.pt';entries['REPORT-KO.md']=project/'docs/external-v18.md'
 entries['NOTICE-PIXIE.txt']=ROOT/'public/pixie/LICENSE.md'
 notice='''v18 research artifact. Local inference only; can_advance=false for every output.
LAD photographs used in training: Tanaka Mujaya, https://www.kaggle.com/datasets/tanakamujaya/lego-assembly-detection-dataset (version2), CC BY4.0. https://github.com/tanamujaya/lego_assembly_detection . Changes: selected real_photos only, RGB preprocessing, paired-reference fine-tuning. Raw photos excluded.
PIXIE evaluation: ZEISS, https://github.com/ZEISS/PIXIE-dataset . README states CC BY4.0 while LICENSE.md states BSD3Clause (NOTICE-PIXIE.txt). Canonical-only references; no evaluation images used for gradients/tuning. Raw photos, meshes and rendered images excluded.
ImageNet-initialized ResNet18: PyTorch torchvision, https://download.pytorch.org/models/resnet18-f37072fd.pth . Pretrained weights retain applicable upstream and ImageNet terms; no broader data rights are asserted.
No origami or missing-only performance claim. See REPORT-KO.md for failed external transfer and comparison limitations.
'''
 run='''# v18 local research inference

This artifact is not a working assembly approval model: all external examples failed registration. Scores are diagnostic only.
Install compatible local dependencies: Python3.11, torch2.6.0+cu124, torchvision0.21.0, numpy, Pillow, opencv-python. CUDA GPU required. No online tracking or account is used by predict.py.
Run: python predict.py photo.jpg --references directory_of_at_least_8_verified_normal_views
Reference photos must belong to the intended target. Output never approves a step and does not provide defect locations.
assets/ contains the frozen reference selector and foreground network; results/ contains three new trained pair classifiers and immutable evaluation records.
Full training/evaluation reproduction additionally requires the original project dependencies, acquired datasets and original frozen v15/v17 artifacts. They are deliberately not included here. Completed experiments have overwrite guards.
No raw images, EXIF, user files, cache tensors, optimizer state or environment logs are included. No artifact upload was performed.
'''
 blocked=[v for k in ['USERPROFILE','USERNAME','COMPUTERNAME'] if (v:=os.environ.get(k)) and len(v)>2];hits=[]
 for name,p in entries.items():
  assert not any(part in ['public','cache','previews','renders'] for part in Path(name).parts)
  if p.suffix in ['.py','.json','.md','.txt']:
   text=p.read_text(encoding='utf-8')
   if any(v.lower() in text.lower() for v in blocked):hits.append(name)
  elif p.suffix in ['.pt','.pth']:
   with zipfile.ZipFile(p) as z:
    for n in z.namelist():
     if n.endswith('data.pkl'):
      b=z.read(n)
      if any(v.encode() in b for v in blocked):hits.append(name)
 assert not hits,'Local identity string detected in release material'
 with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
  for name,p in sorted(entries.items()):z.write(p,name)
  z.writestr('ATTRIBUTION.txt',notice);z.writestr('README.md',run)
 with zipfile.ZipFile(out) as z:assert z.testzip() is None;count=len(z.namelist())
 dump(ROOT/'results/release-verification.json',{'archive':'dist/'+out.name,'sha256':sha(out),'bytes':out.stat().st_size,'entries':count,'known_local_identity_hits':0,'raw_photos_meshes_renders_cache_logs_excluded':True,'checkpoint_pickle_metadata_scanned':True,'uploaded':False});print('Release verified',out.name,out.stat().st_size,sha(out),flush=True)
if __name__=='__main__':main()
