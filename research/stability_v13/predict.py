"""Offline actual-photo inference, research only; no advancement decisions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from experiment import *
from network import backbone,early,features,condition
from cycle import correct
from matching import tensor
from geometry import rgb,descriptor,align,warp
import argparse

def main():
    p=argparse.ArgumentParser();p.add_argument('image',type=Path);p.add_argument('--reference',type=Path,required=True);p.add_argument('--work',required=True);p.add_argument('--route',default='stable_cnn-ensemble-floor');p.add_argument('--selection',type=Path,default=ROOT/'results/selection.json');p.add_argument('--models',type=Path,default=ROOT/'results/models');p.add_argument('--normalization',type=Path,default=ROOT/'results/normalization.json');args=p.parse_args();setup();selection=read(args.selection);b=selection[args.route][args.work];stats=read(args.normalization)['cycle'][args.work]
    for name,digest in zip(b['checkpoint_names'],b['checkpoint_sha256']):assert sha(args.models/name)==digest,'Checkpoint/support mismatch'
    a,size=rgb(args.image);r,_=rgb(args.reference);registration=align(descriptor(a),descriptor(r));r,v=warp(r,registration);base=backbone().cuda().requires_grad_(False)
    with torch.inference_mode():
        q=early(base,tensor(a)).half().float();rf=early(base,tensor(r)).half().float();color=F.interpolate(torch.cat((tensor(a),tensor(r)),1)/255,(96,96),mode='bilinear',align_corners=False).half().float();valid=F.interpolate(torch.from_numpy(v.copy()).float()[None,None].cuda(),(96,96),mode='nearest');rf,rc,moved,_=correct(q,rf,color[:,3:],valid);color=torch.cat((color[:,:3],rc),1);rawfeatures=features(base,q,rf,color).half().float();x=condition(rawfeatures,torch.tensor(stats['center']).cuda(),torch.tensor(stats['scale']).cuda()).half().float();maps=[]
        for name in b['checkpoint_names']:
            m,_=load_model(args.models/name);maps.append(m(x).sigmoid()*valid)
        prob=torch.stack(maps).mean(0);raw=float(image_score(prob)[0]);score=float(torch.tensor((raw-b['center'])/b['scale']).sigmoid());heat=restore(prob.cpu()[0],size)[0];values,indices=heat.flatten().topk(3);member_raw=[float(image_score(p)[0]) for p in maps]
    result={'source':'actual_model_inference','route':args.route,'work':args.work,'raw_map_score':raw,'normal_standardized_score':score,'threshold':b['threshold'],'missing_candidate':score>b['threshold'] if registration['success'] else None,'requires_retake':not registration['success'],'status':'uncertain','can_advance':False,'member_raw_scores':member_raw,'local_corrected_fraction':float(moved.float().mean()),'research_locations':[{'x':(int(i)%96+.5)/96,'y':(int(i)//96+.5)/96,'value':float(v)} for i,v in zip(indices,values) if v>.5] if registration['success'] else [],'limitations':['Score is not a calibrated probability.','Support and expected normal reference must match the work and assembly state.','No validation on arbitrary unseen works or hidden parts.','Normal-support floor is not a guaranteed false-alarm bound.']};print(json.dumps(result,indent=2))
if __name__=='__main__':main()
