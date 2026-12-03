"""Research inference with explicit checkpoint choice; never grants approval."""
from common import *
from network import foundation,prefix,Lego,Origami
from geometry import rgb,descriptor,align,warp,restore
import argparse

def run(task,image,checkpoint,reference=None):
    setup();base=foundation().cuda();bundle=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if task=='origami':
        if bundle.get('task')!='normal_relative_progress_only':raise ValueError('Expected origami progress checkpoint')
        m=Origami(base,bundle['arm']=='tuned_last_block').cuda();m.load_state_dict(bundle['state']);m.eval()
        x=images([image],336).float().cuda()
        with torch.inference_mode():score=float(m(prefix(base,x))[0][0])
        return {'task':'normal_relative_progress_only','source':'actual_model_inference','checkpoint':checkpoint.name,'relative_progress':score,'actual_wrong_fold_model':'unavailable','error_score':None,'status':'uncertain','can_advance':False,'limitations':['Progress is not a correctness score or an exact guide step.','Only normal public demonstrations were available for training.']}
    if 'held' not in bundle:raise ValueError('Expected LEGO checkpoint')
    if reference is None:raise ValueError('A normal expected-state reference is required')
    q,size=rgb(image);r,_=rgb(reference);registration=align(descriptor(q),descriptor(r));r,v=warp(r,registration)
    x=torch.stack([torch.from_numpy(a.copy()).permute(2,0,1) for a in [q,r]]).float().cuda();x=F.interpolate(x,(336,336),mode='bilinear',align_corners=False)
    valid=F.interpolate(torch.from_numpy(v.copy()).float()[None,None].cuda(),(24,24),mode='nearest');m=Lego(base,bundle['arm']=='tuned_last_block').cuda();m.load_state_dict(bundle['state']);m.eval()
    with torch.inference_mode():
        tokens=prefix(base,x);s,p,_,_=m(tokens[:1],tokens[1:],valid);score=float(s.sigmoid()[0]);p=(p.sigmoid()*valid).cpu();full=restore(F.interpolate(p,(48,48),mode='bilinear',align_corners=False)[0],size)[0]
    locations=[]
    if registration['success']:
        val,idx=full.flatten().topk(3)
        locations=[{'x':(int(i)%96+.5)/96,'y':(int(i)//96+.5)/96,'research_heatmap_value':float(s)} for i,s in zip(idx,val) if s>.5]
    return {'task':'reference_conditioned_missing_parts_research','source':'actual_model_inference','checkpoint':checkpoint.name,'raw_research_score':score,'threshold':bundle['threshold'],'raw_missing_candidate':score>bundle['threshold'],'registration_success':registration['success'],'registration_reason':registration['reason'],'requires_retake':not registration['success'],'missing_candidate':bool(score>bundle['threshold']) if registration['success'] else None,'research_locations':locations,'status':'uncertain','can_advance':False,'limitations':['Score is not a calibrated probability.','Reference must depict the intended state and a similar visible view.','Hidden parts and arbitrary unseen works are not validated.','Location maxima are not identified LEGO parts or verified correction instructions.']}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['lego','origami']);p.add_argument('image',type=Path);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--reference',type=Path);args=p.parse_args()
    print(json.dumps(run(args.task,args.image,args.checkpoint,args.reference),ensure_ascii=False,indent=2))
