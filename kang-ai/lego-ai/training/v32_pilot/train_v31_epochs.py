"""Epoch-based MLP diagnostic on the existing V3.1 pilot; nested stage validation."""
import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
from train_v31_pilot import (CLASSES, choose_manifest, folds, extract, make_features,
                             metrics, balanced_weights, block_scale, ridge_fit)


def inner_split(rows, outer_train):
    """One complete stage per development product for validation; no test rows."""
    groups = {}
    y = np.array([CLASSES.index(r['label']) for r in rows])
    for i in outer_train:
        r = rows[i]
        groups.setdefault(str(r['product_id']), set()).add(r['stage_id'])
    best = None
    for stages in itertools.product(*(sorted(groups[p]) for p in sorted(groups))):
        va = np.array([i for i in outer_train if rows[i]['stage_id'] in stages], dtype=int)
        tr = np.array([i for i in outer_train if rows[i]['stage_id'] not in stages], dtype=int)
        if len(tr)==0 or len(va)==0 or set(y[tr]) != set(range(4)):
            continue
        # Prioritize validation class coverage, then class balance, then size near one third.
        counts = np.bincount(y[va], minlength=4)
        key = (int((counts>0).sum()), int(counts.min()), -abs(len(va)-len(outer_train)/3))
        if best is None or key > best[0]: best = (key,tr,va)
    if best is None: raise ValueError('No stage-disjoint inner split with all training classes')
    _,tr,va = best
    if {rows[i]['stage_id'] for i in tr} & {rows[i]['stage_id'] for i in va}: raise ValueError('Stage leak')
    paths = lambda ids: {rows[i][k] for i in ids for k in ('query_dir','reference_dir')}
    if paths(tr)&paths(va): raise ValueError('Image leak')
    return tr,va


def features(base,ref,tr,te,method):
    a,b=block_scale(base[tr],base[te]); a*=np.sqrt(a.shape[1]); b*=np.sqrt(b.shape[1])
    if method=='reference_aware':
        c,d=block_scale(ref[tr],ref[te]); c*=np.sqrt(c.shape[1]); d*=np.sqrt(d.shape[1])
        a=np.concatenate([a,c],1); b=np.concatenate([b,d],1)
    return torch.tensor(a,dtype=torch.float32),torch.tensor(b,dtype=torch.float32)


class Head(nn.Module):
    def __init__(self,n,hidden,dropout):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(n,hidden),nn.LayerNorm(hidden),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden,4))
    def forward(self,x): return self.net(x)


def measure(model,x,y,criterion):
    model.eval()
    with torch.no_grad():
        logits=model(x); pred=logits.argmax(1).numpy(); m=metrics(y.numpy(),pred)
        m['loss']=float(nn.functional.cross_entropy(logits,y))
        m['weighted_loss']=float(criterion(logits,y))
    return m,pred


def fit(x,y,z,t,epochs,hidden,dropout,lr,weight_decay,seed,select=True,verbose=False):
    torch.manual_seed(seed)
    model=Head(x.shape[1],hidden,dropout)
    counts=np.bincount(y.numpy(),minlength=4)
    if (counts==0).any(): raise ValueError('Missing train class')
    criterion=nn.CrossEntropyLoss(weight=torch.tensor(len(y)/(4*counts),dtype=torch.float32))
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=weight_decay)
    history=[]; best=None; best_epoch=epochs
    for epoch in range(1,epochs+1):
        model.train()
        # Full-batch training: only about 40–70 examples; no noisy minibatch weighting.
        opt.zero_grad(); loss=criterion(model(x),y); loss.backward(); opt.step()
        if not select: continue
        train,_=measure(model,x,y,criterion); val,_=measure(model,z,t,criterion)
        history.append({'epoch':epoch,'train':train,'validation':val})
        key=(val['macro_f1'],-val['loss'])
        if best is None or key>best:
            best=key;best_epoch=epoch
        if verbose and (epoch==1 or epoch%10==0 or epoch==epochs):
            print(f'[EPOCH {epoch:03d}] train loss={train["loss"]:.4f} F1={train["macro_f1"]:.4f} | val loss={val["loss"]:.4f} F1={val["macro_f1"]:.4f}',flush=True)
    if select:return best_epoch,history,None,None
    # Outer test is evaluated once only, after epoch selection and refit.
    train,_=measure(model,x,y,criterion); test,pred=measure(model,z,t,criterion)
    return best_epoch,[],{'train':train,'test':test},pred


def run(rows,base,ref,a,verbose=True):
    y=np.array([CLASSES.index(r['label']) for r in rows]); out=[]
    methods=('query_only','reference_aware'); predictions={m:np.full(len(rows),-1) for m in methods}
    for product,outer,te in folds(rows):
        tr,va=inner_split(rows,outer)
        if set(tr)&set(te) or set(va)&set(te): raise ValueError('Outer leak')
        fold={'held_out_product':product,'train_count':len(tr),'validation_count':len(va),'outer_train_count':len(outer),'test_count':len(te),
              'train_stages':sorted({rows[i]['stage_id'] for i in tr}),'validation_stages':sorted({rows[i]['stage_id'] for i in va}),
              'train_labels':dict(Counter(rows[i]['label'] for i in tr)),'validation_labels':dict(Counter(rows[i]['label'] for i in va)),'methods':{}}
        for m in methods:
            if verbose: print('[FOLD]',product,m,'train',len(tr),'val',len(va),'held-out',len(te),flush=True)
            x,z=features(base,ref,tr,va,m)
            args=(a.hidden,a.dropout,a.lr,a.weight_decay,a.seed)
            ep,h,_,_=fit(x,torch.tensor(y[tr]),z,torch.tensor(y[va]),a.epochs,*args,verbose=verbose)
            # Same Ridge feature scaling as the original pilot, for train/validation diagnosis.
            b,c=block_scale(base[tr],base[va]); d,e=block_scale(ref[tr],ref[va])
            if m=='reference_aware':b=np.concatenate([b,d],1);c=np.concatenate([c,e],1)
            coef,bias=ridge_fit(b,np.eye(4)[y[tr]],balanced_weights(y[tr]),alpha=1.)
            ridge={'train':metrics(y[tr],(b@coef+bias).argmax(1)),'validation':metrics(y[va],(c@coef+bias).argmax(1))}
            x,z=features(base,ref,outer,te,m)
            _,_,final,pred=fit(x,torch.tensor(y[outer]),z,torch.tensor(y[te]),ep,*args,select=False)
            predictions[m][te]=pred
            fold['methods'][m]={'selected_epoch':ep,'selected_metrics':h[ep-1],'last_epoch_metrics':h[-1],'ridge_inner':ridge,'refit':final,'history':h}
            if verbose:print('[SELECTED]',ep,'held-out F1',final['test']['macro_f1'],flush=True)
        out.append(fold)
    if any((p<0).any() for p in predictions.values()):raise ValueError('Incomplete predictions')
    return {'folds':out,'pooled_out_of_fold':{m:metrics(y,p) for m,p in predictions.items()}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('dataset/v3_render/pilot_v31'));p.add_argument('--manifest',type=Path)
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--hidden',type=int,default=128);p.add_argument('--dropout',type=float,default=.1)
    p.add_argument('--lr',type=float,default=.001);p.add_argument('--weight-decay',type=float,default=.01);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--output',type=Path,default=Path('results/v31_epochs/report.json'));a=p.parse_args()
    if a.epochs<1 or a.hidden<1 or a.batch_size<1 or not 0<=a.dropout<1 or a.lr<=0 or a.weight_decay<0:p.error('Invalid hyperparameters')
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    root=a.root.resolve();path,rows=choose_manifest(root,a.manifest)
    for _,tr,te in folds(rows):inner_split(rows,tr)
    cache,device=extract(root,rows,a.batch_size);base,ref,maps=make_features(rows,cache,device);del cache,maps
    report=run(rows,base,ref,a)
    report.update(status='PASS',manifest=str(path),manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),sample_count=len(rows),
                  config={k:getattr(a,k) for k in ('epochs','hidden','dropout','lr','weight_decay','seed')},
                  note='Frozen DINOv3; CPU full-batch MLP; validation by stage within outer training products; test product only evaluated after refit. Exploratory pilot, not final test. Ridge inner baseline included; no localization training.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');tmp.replace(a.output)
    csv_path=a.output.with_name('history.csv')
    with csv_path.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['held_out_product','method','epoch','train_loss','validation_loss','train_accuracy','validation_accuracy','train_macro_f1','validation_macro_f1','selected'])
        for fold in report['folds']:
            for m,r in fold['methods'].items():
                for h in r['history']:
                    tr,va=h['train'],h['validation'];w.writerow([fold['held_out_product'],m,h['epoch'],tr['loss'],va['loss'],tr['accuracy'],va['accuracy'],tr['macro_f1'],va['macro_f1'],h['epoch']==r['selected_epoch']])
    print(json.dumps(report['pooled_out_of_fold'],indent=2),flush=True)
    print('[PASS]',a.output,csv_path,flush=True)

if __name__=='__main__':main()
