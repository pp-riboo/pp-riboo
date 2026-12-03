"""Actual photo inference with fixed encoders and normal-bank calibration."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from calibration import *
from segment import Segment
from small import small_features
from foreground_alignment import fg_descriptor,select
from geometry import rgb,descriptor,align,warp
from network import backbone,early,features,condition
from cycle import correct
from matching import tensor
import argparse

def infer(image,references,work,family='v16',policy='reference_bank'):
    assert family in ['v15','v16'] and policy in POLICIES
    out=ROOT/'results'/family;decision=read(out/'decisions.json')[policy][work]
    for path,value in read(ROOT/'results/runtime.json')['files'].items():assert sha(ROOT/path)==value,'Runtime artifact mismatch'
    for member in decision['members']:assert sha(out/member['checkpoint'])==member['sha256'],'Classifier/support mismatch'
    stats=read(ROOT/'results'/('aligned-normalization.json' if family=='v15' else 'normalization-v16.json'))[work];a,_=rgb(image);refs=[rgb(p)[0] for p in references];seg=Segment().cuda();seg.load_state_dict(torch.load(ROOT/'results'/('segmentation.pt' if family=='v15' else 'segmentation-v16.pt'),weights_only=True)['state']);seg.eval()
    with torch.inference_mode():
        batch=torch.stack([torch.from_numpy(p.copy()).permute(2,0,1) for p in [a]+refs]).float().cuda();prob=F.interpolate(seg(F.interpolate(batch,(256,256),mode='bilinear',align_corners=False)).sigmoid(),(96,96),mode='bilinear',align_corners=False).cpu()
    original=align(descriptor(a),descriptor(refs[0]));original['reference']='0';choice=select(fg_descriptor(a,prob[0]),prob[0],[(str(k),fg_descriptor(r,prob[k+1]),prob[k+1]) for k,r in enumerate(refs)],original);selected=int(choice['reference']);registration=choice['registration'];r,v=warp(refs[selected],registration);base=backbone().cuda().requires_grad_(False)
    with torch.inference_mode():
        q=early(base,tensor(a)).half().float();rf=early(base,tensor(r)).half().float();color=F.interpolate(torch.cat((tensor(a),tensor(r)),1)/255,(96,96),mode='bilinear',align_corners=False).half().float();valid=F.interpolate(torch.from_numpy(v.copy()).float()[None,None].cuda(),(96,96),mode='nearest');rf,rc,_,_=correct(q,rf,color[:,3:],valid);raw=features(base,q,rf,torch.cat((color[:,:3],rc),1)).half().float();x=condition(raw,torch.tensor(stats['center']).cuda(),torch.tensor(stats['scale']).cuda()).half().float();mask,meta=region(prob[0],prob[selected+1],registration,valid[0].cpu());roi=roi_describe(x,valid,mask[None].cuda());z=roi if family=='v15' else torch.cat([describe(x,valid),roi,small_features(x,mask[None].cuda())],1);z=z.cpu();members=[torch.load(out/m['checkpoint'],weights_only=True) for m in decision['members']];score=float(scores(members,z,policy)[0]);rawlogit=float(torch.stack([logits(b,z,b['normal_features']) for b in members]).mean(0)[0])
    return {'source':'actual_model_inference','model':'v17-'+family+'-'+policy,'model_score':score,'raw_logit':rawlogit,'threshold':decision['threshold'],'normal_tail_fraction':1-score if policy!='standard' else None,'normal_sample_count':len(members[0]['bank_features']) if policy=='reference_bank' else 10,'missing_candidate':score>decision['threshold'] if registration['success'] else None,'requires_retake':not registration['success'],'registration_success':registration['success'],'selected_reference_index':selected,'status':'uncertain','can_advance':False,'research_locations':[],'limitations':['Empirical normal tail is not missing probability or guaranteed false-alarm control.','Stored normal support/reference bank is specific to work and assembly state.','Image-level research candidate only; no verified repair location or assembly approval.']}

def main():
    p=argparse.ArgumentParser();p.add_argument('image',type=Path);p.add_argument('--reference',type=Path,action='append',required=True);p.add_argument('--work',required=True);p.add_argument('--family',choices=['v15','v16'],default='v16');p.add_argument('--policy',choices=POLICIES,default='reference_bank');a=p.parse_args();setup();print(json.dumps(infer(a.image,a.reference,a.work,a.family,a.policy),indent=2))
if __name__=='__main__':main()
