"""Research inference; explicit expected-normal references, no production approvals."""
from common import *
from network import backbone,early,Detector,image_score,restore96
from matching import tensor,choose
from geometry import rgb,descriptor,align,warp
import argparse

def main():
    p=argparse.ArgumentParser();p.add_argument('image',type=Path);p.add_argument('--reference',type=Path,action='append',required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--support',type=Path);args=p.parse_args();setup();b=backbone().cuda().requires_grad_(False);bundle=torch.load(args.checkpoint,weights_only=True,map_location='cpu');arm=bundle['arm'];a,size=rgb(args.image);qd=descriptor(a);refs=[]
    for i,path in enumerate(args.reference):
        r,_=rgb(path);refs.append((str(i),r,align(qd,descriptor(r))))
    original=refs[0][2];ar,v=warp(refs[0][1],original)
    with torch.inference_mode():
        q=early(b,tensor(a)).half().float();r=early(b,tensor(ar)).half().float();color=F.interpolate(torch.cat((tensor(a),tensor(ar)),1)/255,(96,96),mode='bilinear',align_corners=False).half().float();valid=F.interpolate(torch.from_numpy(v.copy()).float()[None,None].cuda(),(96,96),mode='nearest');choice=0
        if arm!='anchor96':
            matched=choose(b,q,a,refs)
            if matched is not None:
                _,idx,rr,rc,vv,_=matched;r=rr.cuda().float();color=torch.cat((color[:,:3],rc.cuda().float()),1);valid=vv.cuda();choice=int(idx)
        m=Detector(b).cuda();m.load_state_dict(bundle['state']);m.eval();logits,_,_=m(q,r,color,valid);prob=logits.sigmoid()*valid;raw=float(image_score(prob)[0]);heat=restore96(prob.cpu()[0],size)[0];vals,ix=heat.flatten().topk(3)
    support=None;score=None;candidate=None
    if args.support:
        support=read(args.support)[bundle['held']];score=float(torch.tensor((raw-support['center'])/support['scale']).sigmoid());candidate=score>bundle['threshold'] if original['success'] else None
    print(json.dumps({'source':'actual_model_inference','arm':arm,'raw_map_score':raw,'normal_standardized_score':score,'threshold':bundle['threshold'],'missing_candidate':candidate,'status':'uncertain','can_advance':False,'requires_retake':not original['success'],'normal_support_required':10,'reference_index':choice,'research_locations':[{'x':(int(i)%96+.5)/96,'y':(int(i)//96+.5)/96,'value':float(v)} for i,v in zip(ix,vals) if v>.5] if original['success'] else [],'limitations':['Normal-support statistics must be generated with this checkpoint for the intended work and state.','Supplied fold support is for its public research category only.','Score is not a calibrated probability; hidden parts and arbitrary new works are unvalidated.']},indent=2))
if __name__=='__main__':main()
