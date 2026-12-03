"""Fit missing-site localization with interior targets and independently pooled warning evidence."""
import random
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from localize import HERE,BASE,Features,Locator,read,write,sha
from train import dataset,predict,metrics,locations

def targets(masks):
    arr=masks[:,0].cpu().numpy(); maps=[]
    for mask in arr:
        dist=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,3)
        center=dist/(dist.max() or 1.)
        p=(center**2+.05)*mask
        maps.append(p/(p.sum() or 1.))
    return torch.from_numpy(np.stack(maps)).cuda()

def key_at(dy,truth,s,heat,t):
    metric=metrics(dy,s,t);loc=locations(heat,truth,dy,s,t)
    key=(metric['f2']+loc['accepted_peak_in_mask']/loc['missing'],loc['accepted_peak_in_mask'],metric['f2'],-metric['false_alarms'])
    return key,dict(threshold=t,performance=metric,location=loc)

def fit(train,dev,w):
    seed=5827
    torch.manual_seed(seed); random.seed(seed); torch.cuda.manual_seed_all(seed)
    model=Locator().cuda(); ck=torch.load(BASE/'model.pt',map_location='cpu',weights_only=True); model.base.load_state_dict(ck['state'])
    opt=torch.optim.AdamW([{'params':model.base.parameters(),'lr':.00022},{'params':model.context.parameters()},{'params':model.image_head.parameters()}],lr=.0012,weight_decay=.004)
    d=targets(train['m']);dy=dev['y'].cpu().numpy().astype(bool); truth=dev['m'].cpu().numpy()[:,0]
    positives,negatives=[torch.where(train['y']==k)[0].tolist() for k in (1,0)]
    best=None;record=[];initial={k:p.detach().cpu().clone() for k,p in model.named_parameters()}
    for epoch in range(24):
        model.train()
        for step in range(16):
            ix=random.choices(positives,k=7)+random.choices(negatives,k=7)
            x,m,y=train['x'][ix],train['m'][ix],train['y'][ix]; center=d[ix]
            if random.random()<.5: x,m,center=x.flip([-1]),m.flip([-1]),center.flip([-1])
            score,heat=model(x); spatial=F.binary_cross_entropy_with_logits(heat,m,reduction='none')
            inside=(spatial*m).sum((1,2,3))/m.sum((1,2,3)).clamp_min(1)
            # A spatial softmax competes across the *whole* frame, including confidently wrong regions.
            center_ce=-(F.log_softmax(heat[:7].flatten(1),dim=1)*center[:7].flatten(1)).sum(1).mean()
            bg=(spatial*(1-m)).mean((1,2,3));hard=F.softplus((heat-100*m).flatten(1).topk(24).values).mean()
            loss=F.binary_cross_entropy_with_logits(score,y)+.50*(inside+bg).mean()+.18*hard+w*center_ce
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),4.); opt.step()
        s,h=predict(model,dev['x']); options=[key_at(dy,truth,s,h,float(t)) for t in np.r_[np.unique(s),s.max()+1] if np.mean(s[~dy]>=t)<=.2]
        key,row=max(options,key=lambda item:item[0]);record.append(dict(epoch=epoch+1,**row))
        if best is None or key>best:
            best=key; chosen=dict(state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},threshold=row['threshold'],epoch=epoch+1,w=w)
    changes=sum(not torch.equal(initial[k],chosen['state'][k]) for k in initial)
    assert changes>0
    write(HERE/f'train-{w}.json',dict(history=record,updated_tensors=changes,optimizer_steps=384,device=torch.cuda.get_device_name(),parameters=sum(p.numel() for p in model.parameters()),best=list(best)))
    print('finished',w,chosen['epoch'],best,flush=True)
    return best,chosen

def main():
    if (HERE/'frozen.json').exists():raise RuntimeError('This trained release is locked.')
    torch.set_num_threads(2);cv2.setNumThreads(1);features=Features();data=dataset('train',features);dev=dataset('dev',features)
    print('prepared',len(data['rows']),len(dev['rows']),flush=True)
    best,ck=max([fit(data,dev,w) for w in (.25,.75)],key=lambda item:item[0])
    torch.save(ck,HERE/'model.pt'); write(HERE/'frozen.json',dict(sha256=sha(HERE/'model.pt'),source_v57_sha=sha(BASE/'model.pt'),protocol=sha(HERE/'protocol.json'),fitting_code=sha(HERE/'fit.py'),model_code=sha(HERE/'localize.py'),dev_best=list(best),epoch=ck['epoch'],weight=ck['w'],threshold=ck['threshold'],no_external_photos_used=True))

if __name__=='__main__':main()
