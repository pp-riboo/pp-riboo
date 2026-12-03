"""Independent whole-image classifier with unchanged baseline ensemble localization."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from image_decision import *
from network import backbone,early,features,condition
from cycle import correct
from matching import tensor
from geometry import rgb,descriptor,align,warp
import argparse

def main():
    p=argparse.ArgumentParser();p.add_argument('image',type=Path);p.add_argument('--reference',type=Path,required=True);p.add_argument('--work',required=True);p.add_argument('--route',default='image-ensemble-original');p.add_argument('--results',type=Path,default=ROOT/'results');args=p.parse_args();setup();bycat=read(args.results/'image/decisions.json')[args.route];b=bycat[args.work];loc=read(args.results/'selection.json')['baseline-ensemble-original'][args.work];stats=read(args.results/'normalization.json')['cycle'][args.work]
    for member in b['members']:assert sha(args.results/'image'/member['checkpoint'])==member['sha256'],'Classifier/support mismatch'
    for name,digest in zip(loc['checkpoint_names'],loc['checkpoint_sha256']):assert sha(args.results/'models'/name)==digest,'Localizer/support mismatch'
    a,size=rgb(args.image);r,_=rgb(args.reference);registration=align(descriptor(a),descriptor(r));r,v=warp(r,registration);base=backbone().cuda().requires_grad_(False)
    with torch.inference_mode():
        q=early(base,tensor(a)).half().float();rf=early(base,tensor(r)).half().float();color=F.interpolate(torch.cat((tensor(a),tensor(r)),1)/255,(96,96),mode='bilinear',align_corners=False).half().float();valid=F.interpolate(torch.from_numpy(v.copy()).float()[None,None].cuda(),(96,96),mode='nearest');rf,rc,moved,_=correct(q,rf,color[:,3:],valid);color=torch.cat((color[:,:3],rc),1);f=features(base,q,rf,color).half().float();x=condition(f,torch.tensor(stats['center']).cuda(),torch.tensor(stats['scale']).cuda()).half().float();raw=describe(x,valid).cpu();logits=[];maps=[]
        for member in b['members']:bundle=torch.load(args.results/'image'/member['checkpoint'],weights_only=True);logits.append(predict_image(bundle,raw))
        score=float(torch.stack(logits).mean(0).sigmoid()[0])
        for name in loc['checkpoint_names']:m,_=load_model(args.results/'models'/name);maps.append(m(x).sigmoid()*valid)
        prob=torch.stack(maps).mean(0);heat=restore(prob.cpu()[0],size)[0];values,indices=heat.flatten().topk(3)
    print(json.dumps({'source':'actual_model_inference','route':args.route,'work':args.work,'model_score':score,'threshold':b['threshold'],'missing_candidate':score>b['threshold'] if registration['success'] else None,'requires_retake':not registration['success'],'status':'uncertain','can_advance':False,'member_scores':[float(z.sigmoid()[0]) for z in logits],'research_locations':[{'x':(int(i)%96+.5)/96,'y':(int(i)//96+.5)/96,'value':float(v)} for i,v in zip(indices,values) if v>.5] if registration['success'] else [],'limitations':['Image score is not a calibrated probability.','Image decision and localization use separate models and may disagree.','Support and expected normal reference must match work and assembly state.','Repeated benchmark only; unseen works and hidden parts unvalidated.']},indent=2))
if __name__=='__main__':main()
