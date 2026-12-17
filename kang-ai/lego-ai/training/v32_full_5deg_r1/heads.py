"""Fixed product validation. Train-fitted scaling, class weighting and reproducible head checkpoints."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from dataset import LABELS, require, atomic, write, MODEL, REV
from features import auc

def metrics(y,p,labels):
    n=len(labels)
    c=np.zeros((n,n),dtype=int)
    np.add.at(c,(y,p),1)
    a=c.sum(0)+c.sum(1)
    f=np.divide(2*c.diagonal(),a,out=np.zeros(n),where=a>0)
    return dict(accuracy=float(c.trace()/c.sum()),macro_f1=float(f.mean()),
        class_f1=dict(zip(labels,f.tolist())),confusion_matrix=c.tolist(),
        false_normal_rate=float(c[1:,0].sum()/max(1,c[1:].sum())),
        false_error_rate=float(c[0,1:].sum()/max(1,c[0].sum())),samples=len(y))

def inputs(arr,blocks,tr,mlp,device):
    result=[];norm={}
    for k in blocks:
        x=torch.as_tensor(arr[k],device=device)
        mu=x[tr].mean(0)
        scale=(x[tr]-mu).square().sum(1).mean().sqrt().clamp_min(1e-8)
        if mlp:scale=scale/(x.shape[1]**.5)
        result.append((x-mu)/scale)
        norm[k]=(mu.cpu(),scale.cpu())
    return torch.cat(result,1),norm

def ridge(x,y,weights,n):
    w=weights[y].double()
    x=x.double(); t=nn.functional.one_hot(y,num_classes=n).double()
    mx=(x*w[:,None]).sum(0)/w.sum()
    mt=(t*w[:,None]).sum(0)/w.sum()
    X=(x-mx)*w.sqrt()[:,None]; Y=(t-mt)*w.sqrt()[:,None]
    H=X.T@X
    H.diagonal().add_(1.)
    coef=torch.linalg.solve(H,X.T@Y)
    return coef,mt-mx@coef

def head(width,n):
    return nn.Sequential(nn.Linear(width,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,n))

def save(path,obj):
    atomic(path,lambda f:torch.save(obj,f))

def run_method(path,name,arr,blocks,rows,tr,va,device,epochs,seed,binary=False):
    labels=('normal','error') if binary else LABELS
    target='binary_label' if binary else 'label'
    y=np.array([labels.index(r[target]) for r in rows])
    n=len(labels); is_mlp=name.startswith('mlp')
    counts=np.bincount(y[tr],minlength=n)
    require((counts>0).all(),'A training class is missing')
    w=torch.tensor(len(tr)/(n*counts),device=device,dtype=torch.float32)
    Y=torch.as_tensor(y,device=device)
    it=torch.as_tensor(tr,device=device); iv=torch.as_tensor(va,device=device)
    x,scale=inputs(arr,blocks,it,is_mlp,device)
    meta=dict(labels=labels,blocks=blocks,scaling=scale,model=MODEL,revision=REV,method=name,
              width=x.shape[1],seed=seed)
    path.mkdir(parents=True,exist_ok=True)
    last=path/(name+'_last.pt');best_file=path/(name+'_best.pt')
    def evaluate(scores,ix):
        logits=scores[ix]
        pred=logits.argmax(1).cpu().numpy()
        r=metrics(y[ix.cpu().numpy()],pred,labels)
        r['loss']=float(nn.functional.cross_entropy(logits,Y[ix]))
        return r
    if not is_mlp:
        coef,bias=ridge(x[it],Y[it],w,n)
        scores=x.double()@coef+bias
        save(best_file,dict(meta,coef=coef.cpu(),bias=bias.cpu()))
        best_epoch=None
    else:
        torch.manual_seed(seed)
        net=head(x.shape[1],n).to(device)
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
        history=[];best=None;start=1
        if last.exists():
            ck=torch.load(last,map_location='cpu',weights_only=True)
            net.load_state_dict(ck['network']);opt.load_state_dict(ck['optimizer'])
            torch.set_rng_state(ck['rng']);torch.cuda.set_rng_state(ck['cuda_rng'],device)
            history=ck['history'];best=ck['best'];start=len(history)+1
        for epoch in range(start,epochs+1):
            net.train();opt.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(net(x[it]),Y[it],weight=w)
            require(bool(torch.isfinite(loss)),'Non-finite loss')
            loss.backward();opt.step()
            net.eval()
            with torch.no_grad():
                logits=net(x)
                a=evaluate(logits,it);b=evaluate(logits,iv)
            history.append(dict(epoch=epoch,train=a,validation=b))
            criterion=(b['macro_f1'],-b['loss'])
            if best is None or criterion>best:
                best=criterion
                save(best_file,dict(meta,network=net.state_dict(),epoch=epoch,validation=b))
            if epoch%10==0 or epoch==1 or epoch==epochs:
                print(f'[{name} {epoch}/{epochs}] train F1 {a["macro_f1"]:.4f} val F1 {b["macro_f1"]:.4f}',flush=True)
                write(path/(name+'_epochs.json'),history)
                save(last,dict(network=net.state_dict(),optimizer=opt.state_dict(),history=history,
                               rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device),best=best))
        ck=torch.load(best_file,map_location='cpu',weights_only=True)
        net.load_state_dict(ck['network']);net.eval()
        with torch.no_grad():scores=net(x)
        best_epoch=ck['epoch']
    pred=scores[iv].argmax(1).cpu().tolist()
    result=dict(best_epoch=best_epoch,train=evaluate(scores,it),validation=evaluate(scores,iv))
    write(path/(name+'_validation.json'),[dict(sample_id=rows[i]['sample_id'],actual=rows[i][target],
           predicted=labels[j]) for i,j in zip(va,pred)])
    print('[VALIDATION]',name,result['validation'],flush=True)
    return result

def diagnostic(arr,rows,va):
    ref={rows[i]['view_id']:i for i in va if rows[i]['label']=='normal'}
    err=[i for i in va if rows[i]['label']!='normal']
    y=np.array([rows[i]['label']!='normal' for i in va])
    out={}
    for j,k in enumerate(['direct','local']):
        s=arr['scores'][:,j]
        d=s[err]-s[[ref[rows[i]['view_id']] for i in err]]
        p=arr['patch_auc'][err,j]
        good=p[np.isfinite(p)]
        out[k]=dict(roi_pair_win=float(((d>0)+.5*(d==0)).mean()),image_auc=auc(s[va],y),
                    patch_auc=float(good.mean()) if len(good) else None,patch_count=len(good))
    return out

def train(data,arr,path,device,epochs=100,seed=42):
    four={k:v[data.indices] for k,v in arr.items()}
    results={'validation_diagnostics':diagnostic(four,data.four,data.va4)}
    for name,blocks in [('ridge_query',['query']),('ridge_reference',['query','reference']),('ridge_roi',['roi']),
                        ('mlp_query',['query']),('mlp_reference',['query','reference'])]:
        results[name]=run_method(path,name,four,blocks,data.four,data.tr4,data.va4,device,epochs,seed)
    results['mlp_binary_reference']=run_method(path,'mlp_binary_reference',arr,['query','reference'],
                          data.rows,data.tr2,data.va2,device,epochs,seed,binary=True)
    write(path/'report.json',dict(status='PASS',setup=data.summary,methods=results,epochs=epochs,seed=seed))
