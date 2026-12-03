"""Compare both frozen models on previously selected photos. Only scoring reads withheld labels."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
import torch
from PIL import Image

from localize import HERE,BASE,ROOT,Features,Segment,load,read,write,sha
from train import dataset,metrics,locations,predict

def models():
    lock=read(HERE/'frozen.json'); assert all(sha(HERE/p)==lock[k] for p,k in [('fit.py','fitting_code'),('localize.py','model_code'),('protocol.json','protocol')])
    net,t=load(); v57=Segment().cuda().eval(); old=torch.load(BASE/'model.pt',map_location='cpu',weights_only=True)
    assert sha(BASE/'model.pt')==lock['source_v57_sha']; v57.load_state_dict(old['state']); return {'v57':(v57,old['threshold']),'v58':(net,t)}

def point(array,box):
    row,col=divmod(int(np.argmax(array)),40); left,top,right,bottom=box
    return [(left+(col+.5)*(right-left)/40)/320,(top+(row+.5)*(bottom-top)/40)/320]

def predict_external(nets,features):
    rows=read(HERE/'external-plan.json')['rows'];source={r['upstream']:r for r in read(HERE/'acquisition.json')['files']}; predictions=[]
    for r in rows:
        camera=source[r['source']]; image=HERE/camera['path'];assert sha(image)==camera['sha256']
        refs=sorted((ROOT/'research/external_v18/renders'/r['model']).glob('*.png'))[::3];assert len(refs)==24
        # The correct object ID and complete CAD reference bank are provided, as in v57.
        x,box=features.input(image,refs); out=dict(input=camera['path'],sha256=camera['sha256'],work=r['model'],cropped_box_320=box)
        for version,(net,t) in nets.items():
            s,h=predict(net,x[None].cuda());out[version]=dict(warning=bool(s[0]>=t),score=float(s[0]),point=point(h[0],box))
        predictions.append(out)
    write(HERE/'external-predictions.json',predictions)

def score_external():
    preds=read(HERE/'external-predictions.json');labels={r['photo']:r for r in read(HERE/'withheld-labels.json')['photos']};output={};scored=[]
    for row in preds:
        truth=labels[row['input']];r=dict(input=row['input'],truth_scenario=truth['state'],abnormal=truth['abnormal'],pure=truth['pure_removal'],visible_mask_pixels=truth.get('mask_pixels'))
        for version in ('v57','v58'):
            p=row[version];r[version]=dict(**p,peak_in_visible_loss=None)
            if truth['mask'] and truth['mask_pixels']:
                path=HERE/truth['mask']; assert sha(path)==truth['mask_sha256'];pixels=np.asarray(Image.open(path));h,w=pixels.shape
                x,y=p['point']; xx=min(w-1,int(x*w));yy=min(h-1,int(y*h));r[version]['peak_in_visible_loss']=bool(pixels[yy,xx])
        scored.append(r)
    for version in ('v57','v58'):
        pure=[r for r in scored if r['pure'] and r['visible_mask_pixels']];errors=[r for r in scored if r['abnormal']];normal=[r for r in scored if not r['abnormal']]
        output[version]=dict(incorrect=len(errors),all_incorrect_alerts=sum(r[version]['warning'] for r in errors),normal=len(normal),normal_false_alarms=sum(r[version]['warning'] for r in normal),visible_pure_removals=len(pure),confirmed_removal_warning=sum(r[version]['warning'] for r in pure),peak_in_loss=sum(r[version]['peak_in_visible_loss'] for r in pure),correct_alert_at_removed_location=sum(r[version]['warning'] and r[version]['peak_in_visible_loss'] for r in pure))
    write(HERE/'external-scored.json',scored);return output

def historical(nets,features):
    d=dataset('test',features); y=d['y'].cpu().numpy().astype(bool);target=d['m'].cpu().numpy()[:,0];out={};rows=[]
    for name,(net,t) in nets.items():
        s,h=predict(net,d['x']);out[name]=dict(decision=metrics(y,s,t),location=locations(h,target,y,s,t))
        for i,r in enumerate(d['rows']):
            if name=='v57': rows.append(dict(image=r['image'],category=r['category'],truth=bool(y[i])))
            rp,cp=divmod(int(np.argmax(h[i])),40);rows[i][name]=dict(score=float(s[i]),warning=bool(s[i]>=t),point=point(h[i],d['boxes'][i]),legacy_grid_in_mask=bool(target[i,rp,cp]) if y[i] else None)
    for name in nets:
        actual=sum(r[name]['warning'] and bool(r[name]['legacy_grid_in_mask']) for r in rows if r['truth']);assert actual==out[name]['location']['accepted_peak_in_mask']
    write(HERE/'historical-predictions.json',rows);return out

if __name__=='__main__':
    nets=models();f=Features();predict_external(nets,f);fresh=score_external(); old=historical(nets,f);write(HERE/'results.json',dict(PIXIE_new_photos=fresh,MAD_historical=old));print(fresh,old,flush=True)
