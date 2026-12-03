"""Real local-photo inference. Research output never grants assembly approval."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from crossfit import *
from segment import load_segment
from foreground_alignment import fg_descriptor,select
from geometry import rgb,descriptor,align,warp
from network import backbone,early,features,condition
from cycle import correct
from matching import tensor
import argparse

def infer(image,references,work):
    out=ROOT/'results/expanded';decision=read(out/'decisions.json')[work];runtime=read(ROOT/'results/runtime.json')
    for path,value in runtime['files'].items():assert sha(ROOT/path)==value,'Runtime artifact mismatch'
    for member in decision['members']:assert sha(out/member['checkpoint'])==member['sha256'],'Classifier/support mismatch'
    stats=read(ROOT/'results/aligned-normalization.json')[work];a,_=rgb(image);refs=[rgb(p)[0] for p in references];seg=load_segment()
    with torch.inference_mode():
        batch=torch.stack([torch.from_numpy(p.copy()).permute(2,0,1) for p in [a]+refs]).float().cuda();prob=F.interpolate(seg(F.interpolate(batch,(256,256),mode='bilinear',align_corners=False)).sigmoid(),(96,96),mode='bilinear',align_corners=False).cpu()
    original=align(descriptor(a),descriptor(refs[0]));original['reference']='0';choice=select(fg_descriptor(a,prob[0]),prob[0],[(str(k),fg_descriptor(r,prob[k+1]),prob[k+1]) for k,r in enumerate(refs)],original);selected=int(choice['reference']);registration=choice['registration'];r,v=warp(refs[selected],registration);base=backbone().cuda().requires_grad_(False)
    with torch.inference_mode():
        q=early(base,tensor(a)).half().float();rf=early(base,tensor(r)).half().float();color=F.interpolate(torch.cat((tensor(a),tensor(r)),1)/255,(96,96),mode='bilinear',align_corners=False).half().float();valid=F.interpolate(torch.from_numpy(v.copy()).float()[None,None].cuda(),(96,96),mode='nearest');rf,rc,_,_=correct(q,rf,color[:,3:],valid);raw=features(base,q,rf,torch.cat((color[:,:3],rc),1)).half().float();x=condition(raw,torch.tensor(stats['center']).cuda(),torch.tensor(stats['scale']).cuda()).half().float();mask,meta=region(prob[0],prob[selected+1],registration,valid[0].cpu());z=roi_describe(x,valid,mask[None].cuda()).cpu();logits=[normalized_logits(torch.load(out/m['checkpoint'],weights_only=True),z) for m in decision['members']];score=float(torch.stack(logits).mean(0).sigmoid()[0])
    return {'source':'actual_model_inference','model':'v15-expanded-crossfit','model_score':score,'threshold':decision['threshold'],'missing_candidate':score>decision['threshold'] if registration['success'] else None,'requires_retake':not registration['success'],'registration_success':registration['success'],'selected_reference_index':selected,'foreground_fraction':meta['foreground_fraction'],'region_fallback':meta['fallback'],'status':'uncertain','can_advance':False,'research_locations':[],'limitations':['Not a calibrated missing probability.','Image-level candidate only; no validated part identity/location or repair sequence.','Stored normal support is work/state-specific; other works need new normal support and calibration.','Synthetic segmentation accuracy is not real-assembly missing accuracy.']}

def main():
    p=argparse.ArgumentParser();p.add_argument('image',type=Path);p.add_argument('--reference',type=Path,action='append',required=True);p.add_argument('--work',required=True);a=p.parse_args();setup();print(json.dumps(infer(a.image,a.reference,a.work),indent=2))
if __name__=='__main__':main()
