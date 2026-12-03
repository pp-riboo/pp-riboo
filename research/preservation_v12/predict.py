"""Actual two-reference-stream inference; all decisions remain research-only."""
from common import *
from network import backbone,early,features,condition,Head,image_score,restore
from matching import tensor,choose
from geometry import rgb,descriptor,align,warp
import argparse

def main():
    p=argparse.ArgumentParser();p.add_argument('image',type=Path);p.add_argument('--reference',type=Path,action='append',required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--normalization',type=Path,required=True);p.add_argument('--support',type=Path,required=True);args=p.parse_args();setup();bundle=torch.load(args.checkpoint,map_location='cpu',weights_only=True);norm=read(args.normalization)[bundle['held']];support=read(args.support)[bundle['held']];assert support['checkpoint_sha256']==sha(args.checkpoint),'Support belongs to a different checkpoint';b=backbone().cuda().requires_grad_(False);a,size=rgb(args.image);d=descriptor(a);refs=[]
    for i,path in enumerate(args.reference):
        r,_=rgb(path);refs.append((str(i),r,align(d,descriptor(r))))
    original=refs[0][2];r,v=warp(refs[0][1],original)
    with torch.inference_mode():
        q=early(b,tensor(a)).half().float();ar=early(b,tensor(r)).half().float();color=F.interpolate(torch.cat((tensor(a),tensor(r)),1)/255,(96,96),mode='bilinear',align_corners=False).half().float();valid=F.interpolate(torch.from_numpy(v.copy()).float()[None,None].cuda(),(96,96),mode='nearest');anchor=features(b,q,ar,color).half().float();matched=choose(b,q,a,refs);mc=anchor;mv=valid
        if matched is not None:
            _,idx,mr,rc,mv,_=matched;mv=mv.cuda();mc=features(b,q,mr.cuda().float(),torch.cat((color[:,:3],rc.cuda().float()),1)).half().float()
        protected=torch.maximum(anchor,torch.where(mv.bool(),mc,anchor));preserved=bool((protected>=anchor).all());raw=mc if bundle['arm']=='matched_real' else protected
        if bundle['arm']=='matched_real':valid=valid*mv
        x=condition(raw,torch.tensor(norm['center']).cuda(),torch.tensor(norm['scale']).cuda()).half().float();m=Head().cuda();m.load_state_dict(bundle['state']);m.eval();prob=m(x).sigmoid()*valid;rawscore=float(image_score(prob)[0]);score=float(torch.tensor((rawscore-support['center'])/support['scale']).sigmoid());heat=restore(prob.cpu()[0],size)[0];values,indices=heat.flatten().topk(3)
    print(json.dumps({'source':'actual_model_inference','arm':bundle['arm'],'raw_map_score':rawscore,'normal_standardized_score':score,'threshold':bundle['threshold'],'missing_candidate':bool(score>bundle['threshold']) if original['success'] else None,'requires_retake':not original['success'],'status':'uncertain','can_advance':False,'anchor_input_evidence_preserved':preserved if bundle['arm']!='matched_real' else None,'research_locations':[{'x':(int(i)%96+.5)/96,'y':(int(i)//96+.5)/96,'value':float(v)} for i,v in zip(indices,values) if v>.5] if original['success'] else [],'limitations':['Input evidence preservation does not guarantee output correctness.','Support statistics must match this checkpoint and the intended work/state.','Provided public fold support does not validate arbitrary new works.','Score is not a calibrated probability.']},indent=2))
if __name__=='__main__':main()
