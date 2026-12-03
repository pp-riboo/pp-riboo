import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from common import *
from network import backbone,early,features,condition,Head,image_score,restore
from cycle import correct
from matching import tensor
from geometry import rgb,descriptor,align,warp
import argparse

def main():
    p=argparse.ArgumentParser();p.add_argument('image',type=Path);p.add_argument('--reference',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--normalization',type=Path,required=True);p.add_argument('--support',type=Path,required=True);args=p.parse_args();setup();b=backbone().cuda().requires_grad_(False);bundle=torch.load(args.checkpoint,weights_only=True);mode='anchor' if bundle['arm']=='anchor_only' else 'cycle';stats=read(args.normalization)[mode][bundle['held']];support=read(args.support)[bundle['held']];assert support['checkpoint_sha256']==sha(args.checkpoint),'Support does not match checkpoint';a,size=rgb(args.image);r,_=rgb(args.reference);registration=align(descriptor(a),descriptor(r));r,v=warp(r,registration)
    with torch.inference_mode():
        q=early(b,tensor(a)).half().float();rfeatures=early(b,tensor(r)).half().float();color=F.interpolate(torch.cat((tensor(a),tensor(r)),1)/255,(96,96),mode='bilinear',align_corners=False).half().float();valid=F.interpolate(torch.from_numpy(v.copy()).float()[None,None].cuda(),(96,96),mode='nearest');moved=torch.zeros_like(valid,dtype=torch.bool)
        if mode=='cycle':rfeatures,rc,moved,point=correct(q,rfeatures,color[:,3:],valid);color=torch.cat((color[:,:3],rc),1)
        rawfeatures=features(b,q,rfeatures,color).half().float();x=condition(rawfeatures,torch.tensor(stats['center']).cuda(),torch.tensor(stats['scale']).cuda()).half().float();m=Head().cuda();m.load_state_dict(bundle['state']);m.eval();prob=m(x).sigmoid()*valid;raw=float(image_score(prob)[0]);score=float(torch.tensor((raw-support['center'])/support['scale']).sigmoid());heat=restore(prob.cpu()[0],size)[0];values,indices=heat.flatten().topk(3)
    print(json.dumps({'source':'actual_model_inference','arm':bundle['arm'],'raw_map_score':raw,'normal_standardized_score':score,'threshold':bundle['threshold'],'missing_candidate':score>bundle['threshold'] if registration['success'] else None,'requires_retake':not registration['success'],'status':'uncertain','can_advance':False,'local_corrected_fraction':float(moved.float().mean()),'research_locations':[{'x':(int(i)%96+.5)/96,'y':(int(i)//96+.5)/96,'value':float(v)} for i,v in zip(indices,values) if v>.5] if registration['success'] else [],'limitations':['Support is specific to this work,state and checkpoint.','Cycle consistency is not verified 3D part correspondence.','Hidden parts and arbitrary unseen works remain unvalidated.','Score is not a calibrated probability.']},indent=2))
if __name__=='__main__':main()
