"""Explicit normal-conditioned research inference; no automatic category selection."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from common import *
from network import backbone,early,image_score,restore96
from matching import tensor,choose
from geometry import rgb,descriptor,align,warp
from followup import Head,features,condition
import argparse

def main():
    p=argparse.ArgumentParser();p.add_argument('image',type=Path);p.add_argument('--reference',type=Path,action='append',required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--normalization',type=Path,required=True);p.add_argument('--support',type=Path,required=True);a=p.parse_args();setup();bundle=torch.load(a.checkpoint,weights_only=True);stats=read(a.normalization)[bundle['held']];support=read(a.support)[bundle['held']];b=backbone().cuda().requires_grad_(False);qimage,size=rgb(a.image);desc=descriptor(qimage);refs=[]
    for i,path in enumerate(a.reference):
        r,_=rgb(path);refs.append((str(i),r,align(desc,descriptor(r))))
    original=refs[0][2];warped,v=warp(refs[0][1],original)
    with torch.inference_mode():
        q=early(b,tensor(qimage)).half().float();r=early(b,tensor(warped)).half().float();color=F.interpolate(torch.cat((tensor(qimage),tensor(warped)),1)/255,(96,96),mode='bilinear',align_corners=False).half().float();valid=F.interpolate(torch.from_numpy(v.copy()).float()[None,None].cuda(),(96,96),mode='nearest');matched=choose(b,q,qimage,refs)
        if matched is not None:
            _,_,rr,rc,vv,_=matched;r=rr.cuda().float();color=torch.cat((color[:,:3],rc.cuda().float()),1);valid=vv.cuda()
        rawfeatures=features(b,q,r,color).half().float();x=condition(rawfeatures,torch.tensor(stats['center']).cuda(),torch.tensor(stats['scale']).cuda()).half().float();m=Head().cuda();m.load_state_dict(bundle['state']);m.eval();prob=m(x).sigmoid()*valid;raw=float(image_score(prob)[0]);score=float(torch.tensor((raw-support['center'])/support['scale']).sigmoid());heat=restore96(prob.cpu()[0],size)[0];values,indices=heat.flatten().topk(3)
    print(json.dumps({'source':'actual_model_inference','arm':bundle['arm'],'raw_map_score':raw,'normal_standardized_score':score,'threshold':bundle['threshold'],'missing_candidate':bool(score>bundle['threshold']) if original['success'] else None,'requires_retake':not original['success'],'status':'uncertain','can_advance':False,'research_locations':[{'x':(int(i)%96+.5)/96,'y':(int(i)//96+.5)/96,'value':float(v)} for i,v in zip(indices,values) if v>.5] if original['success'] else [],'limitations':['Normalization and score support must be for the intended work/state and this checkpoint.','Supplied research support does not validate arbitrary new works.','Not an approval or calibrated probability.']},indent=2))
if __name__=='__main__':main()
