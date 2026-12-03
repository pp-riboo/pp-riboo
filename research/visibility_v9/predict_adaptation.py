"""Known-category view-fold research model; first reference is original v8 anchor."""
from common import *
from geometry import rgb,warp,align,descriptor as old_descriptor
from matching import descriptor
from network import EarlyEncoder,Comparator
import argparse

@torch.inference_mode()
def predict(path,references,fold,allow_research_fallback=False,device=None):
    setup();device=device or ('cuda' if torch.cuda.is_available() else 'cpu');out=ROOT/'results/lego';dest=ROOT/'results/adaptation';entry=next((f for f in read(dest/'folds.json') if f['held_view_group']==fold),None)
    if entry is None or not references:raise ValueError('View-fold0/1/2 and at least one normal reference required')
    q,_=rgb(path);refs=[rgb(p)[0] for p in references[:3]];anchor=align(old_descriptor(q),old_descriptor(refs[0]))
    if not anchor['success'] and not allow_research_fallback:return {'source':'unavailable','status':'needs_retake','score':None,'alignment_success':False,'can_advance':False,'approved_regions':[]}
    ck=dest/f'scorpion-viewfold-{fold}.pt';encpath=out/'encoder.pt'
    if sha(ck)!=entry['checkpoint_sha256'] or sha(encpath)!=read(out/'prepared.json')['encoder_sha256']:raise ValueError('Checkpoint hash mismatch')
    early=EarlyEncoder(torch.load(encpath,weights_only=True,map_location='cpu')['state']).to(device).eval()
    def encode(a):
        x=torch.from_numpy(a.copy()).permute(2,0,1)[None].to(device).float();return early(F.interpolate(x,size=(288,288),mode='bilinear',align_corners=False))[0].half().float()
    qx=encode(q);rr=[];vv=[];transformations=[anchor]
    for ref in refs[1:]:transformations.append(align(descriptor(q),descriptor(ref)))
    for j,(ref,a) in enumerate(zip(refs,transformations)):
        if j>0 and not a['success']:continue
        warped,valid=warp(ref,a);rr.append(encode(warped));vv.append(F.interpolate(torch.from_numpy(valid.copy()).float()[None,None],size=(18,18),mode='nearest')[0].to(device))
    counts=[1.]*len(rr)+[0.]*(3-len(rr));n=len(rr)
    while len(rr)<3:rr.append(torch.zeros_like(rr[0]));vv.append(torch.zeros_like(vv[0]))
    model=Comparator(finetune=False).to(device).eval();bundle=torch.load(ck,weights_only=True,map_location='cpu');model.load_state_dict(bundle['state']);logit,_=model(qx[None],torch.stack(rr)[None],torch.stack(vv)[None],torch.tensor([counts],device=device));value=float(logit.sigmoid()[0])
    return {'source':'model','status':'uncertain','score':value,'threshold':bundle['threshold'],'raw_missing_prediction':value>bundle['threshold'],'alignment_success':anchor['success'],'reference_count':n,'category':'Scorpion','held_view_group':fold,'task':'known-public-category view-block adaptation','can_advance':False,'approved_regions':[],'score_is_calibrated_probability':False,'limitation':'OOF view-fold model, not a deployable unseen-work approver; physical-session independence unverified.'}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('image',type=Path);parser.add_argument('--reference',action='append',type=Path,required=True);parser.add_argument('--fold',type=int,choices=[0,1,2],required=True);parser.add_argument('--research-fallback',action='store_true');a=parser.parse_args();print(json.dumps(predict(a.image,a.reference,a.fold,a.research_fallback),indent=2))
