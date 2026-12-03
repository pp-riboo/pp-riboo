"""Research-only single photo + normal reference directory inference, fully local."""
from train import *
from geometry import rgb,descriptor,align,warp
from foreground_alignment import fg_descriptor,select
from segment import Segment
import argparse

@torch.inference_mode()
def prepare_pair(photo,references):
 files=sorted(p for p in Path(references).iterdir() if p.suffix.lower() in ['.jpg','.jpeg','.png']);assert len(files)>=8,'At least8 known-normal reference views required';query=Path(photo);queryhash=sha(query);files=[p for p in files if sha(p)!=queryhash];assert len(files)>=8
 assets=ROOT/'assets';weight=assets/'resnet18-f37072fd.pth' if assets.exists() else R/'lego_mad_v2/weights/resnet18-f37072fd.pth';segweight=assets/'segmentation.pt' if assets.exists() else R/'calibration_v15/results/segmentation.pt'
 base=encoder(torch.load(weight,weights_only=True,map_location='cpu')).cuda().eval();a=rgb(query)[0];refs=[rgb(p)[0] for p in files];arrays=[a]+refs;embedding=[]
 for j in range(0,len(arrays),16):
  x=torch.stack([torch.from_numpy(x).permute(2,0,1) for x in arrays[j:j+16]]).float().cuda();embedding.append(F.normalize(base(normalize(x)),dim=1).cpu())
 e=torch.cat(embedding);ids=sorted(range(len(files)),key=lambda j:-float(e[0]@e[j+1]))[:8];seg=Segment().cuda().eval();seg.load_state_dict(torch.load(segweight,weights_only=True,map_location='cpu')['state']);selected=[a]+[refs[j] for j in ids];batch=torch.stack([torch.from_numpy(x).permute(2,0,1) for x in selected]).float().cuda();probs=F.interpolate(seg(F.interpolate(batch,(256,256),mode='bilinear',align_corners=False)).sigmoid(),(96,96),mode='bilinear',align_corners=False).cpu();orig=align(descriptor(a),descriptor(refs[ids[0]]));orig['reference']=str(ids[0]);choice=select(fg_descriptor(a,probs[0]),probs[0],[(str(j),fg_descriptor(refs[j],probs[k+1]),probs[k+1]) for k,j in enumerate(ids)],orig);ref,_=warp(refs[int(choice['reference'])],choice['registration']);pair=torch.cat([torch.from_numpy(x.copy()).permute(2,0,1)[None] for x in [a,ref]],1).float().cuda();pair=F.interpolate(pair,(224,224),mode='bilinear',align_corners=False).byte().cpu();return pair,choice['registration']

def main():
 p=argparse.ArgumentParser();p.add_argument('photo');p.add_argument('--references',required=True,help='Directory containing only verified normal views for this target, or canonical renders');args=p.parse_args();setup();selection=read(ROOT/'results/selection-before-external.json');pair,reg=prepare_pair(args.photo,args.references);zs=[]
 for item in selection['members']:
  path=ROOT/'results'/item['checkpoint'];assert sha(path)==item['sha256'];m=PairClassifier().cuda();m.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['state']);zs.append(infer(m,pair));del m
 score=float(torch.stack(zs).mean().sigmoid());threshold=selection['ensemble_dev']['threshold'];print(json.dumps({'model':'v18-research','error_score':score,'score_is_calibrated_probability':False,'research_error_flag':score>=threshold,'threshold':threshold,'registration_success':reg['success'],'registration_reason':reg['reason'],'status':'uncertain' if reg['success'] else 'needs_retake','can_advance':False,'limitations':['General assembly-defect experiment; missing-only/origami diagnosis not validated.','No precise defect location or repair instruction.','Canonical-render to real-camera transfer failed or remains unvalidated; score is for research only.'],'uploads':False},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
