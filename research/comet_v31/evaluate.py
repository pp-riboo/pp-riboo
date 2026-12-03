"""Open held views only after freezing. Report real photos separately, no retuning."""
from pathlib import Path
import json,sys,importlib.util,hashlib
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from run import prepare,read,write,AREA,OUT,ROOT,sha,records
from predict import Predictor

def main():
    assert (OUT/'frozen.json').exists();assert not (OUT/'evaluation.json').exists(),'Evaluation already frozen; do not tune to these results'
    model=Predictor(OUT,'cuda');data=prepare('test');events=[]
    for r,note in zip(records('test'),data['notes']):
        with Image.open(AREA/r['image']) as im:pred=model.predict(im.convert('RGB'),int(r['step_id'][-2:])-1)
        label=0 if r['kind']=='normal' else 1 if r['kind']=='target' and r['step_id']!='comet-01' and note['visible_difference']>.001 else 2
        events.append(dict(id=r['id'],step=r['step_id'],truth=label,kind=r['kind'],visible_difference=note['visible_difference'],**pred))
    summary={}
    for stage in range(6):
        rows=[r for r in events if r['step']==f'comet-{stage+1:02d}']
        summary[f'comet-{stage+1:02d}']=dict(normal=sum(r['truth']==0 for r in rows),normal_candidates=sum(r['truth']==0 and r['decision']=='normal_candidate' for r in rows),
            target_visible=sum(r['truth']==1 for r in rows),target_guidance=sum(r['truth']==1 and r['decision']=='target_missing' for r in rows),
            wrong_normal_candidates=sum(r['truth']!=0 and r['decision']=='normal_candidate' for r in rows),wrong_part_guidance=sum(r['truth']!=1 and r['decision']=='target_missing' for r in rows),
            abstained=sum(r['decision']=='uncertain' for r in rows),total=len(rows))
    # Old frozen model comparison: same held images, same stage provided; normal
    # bank restricted to this experiment's train renders. Threshold is unchanged.
    spec=importlib.util.spec_from_file_location('v29_comparison',ROOT/'research/multiview_v29/predict.py');oldmod=importlib.util.module_from_spec(spec);spec.loader.exec_module(oldmod)
    old=oldmod.Predictor(ROOT/'research/multiview_v29/results');old.net=old.net.cuda();old.encoder=old.encoder.cuda();old.device='cuda';baselines=[]
    core=old.core
    for stage in range(6):
        refs=[r for r in records('train') if r['kind']=='normal' and r['step_id']==f'comet-{stage+1:02d}'][::2]
        bank=[]
        for r in refs:
            with Image.open(AREA/r['image']) as im:bank.append(core.encode_image(old.encoder,im.convert('RGB'),'cuda'))
        with torch.inference_mode():
            cal=[]
            for i,q in enumerate(bank):
                x,_=core.residual(q,bank[:i]+bank[i+1:],3,'cuda');s,_=old.net(x[None].cuda());cal.append(float(s[0]))
            center=float(np.median(cal));scale=max(.25,float((np.quantile(cal,.75)-np.quantile(cal,.25))/1.349))
            for r in [r for r in records('test') if r['step_id']==f'comet-{stage+1:02d}']:
                with Image.open(AREA/r['image']) as im:q=core.encode_image(old.encoder,im.convert('RGB'),'cuda')
                x,_=core.residual(q,bank,3,'cuda');s,_=old.net(x[None].cuda());score=(float(s[0])-center)/scale;baselines.append(dict(id=r['id'],error=score>=old.threshold,score=score))
    public=[]
    for r in read(AREA/'photo-evaluation-plan.json')['records']:
        with Image.open(AREA/'public'/f"{r['id']}.jpg") as im:
            im=im.convert('RGB');w,h=im.size;a,b,c,d=r['crop'];photo=im.crop((round(a*w),round(b*h),round(c*w),round(d*h)))
        public.append({**r,**model.predict(photo,r['step'])})
    write(OUT/'evaluation.json',dict(checkpoint_sha256=sha(OUT/'head.pt'),scope='Held synthetic viewpoints; not validated real assembly accuracy',summary=summary,records=events,v29=baselines,public_photos=public,real_missing_photos=0,real_photo_approval_validated=False))
    print(json.dumps({'synthetic':summary,'public_photos':public},ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
