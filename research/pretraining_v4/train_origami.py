"""VICReg-style feature training without fold-error or shape labels in encoder loss."""
from common import *
import time

def view(x):
    n=len(x);theta=x.new_zeros((n,2,3));a=(torch.rand(n,device=x.device)-.5)*.25;s=.85+.15*torch.rand(n,device=x.device)
    theta[:,0,0]=a.cos()*s;theta[:,1,1]=a.cos()*s;theta[:,0,1]=-a.sin()*s;theta[:,1,0]=a.sin()*s
    theta[:,:,2]=(torch.rand(n,2,device=x.device)-.5)*.1
    x=F.grid_sample(x,F.affine_grid(theta,x.shape,align_corners=False),align_corners=False,padding_mode='border')
    x=x*(.8+.4*torch.rand(n,3,1,1,device=x.device))
    return normalize(x.clamp(0,255))
def vicreg(a,b):
    a=a.float();b=b.float();invariance=F.mse_loss(a,b)
    variance=.5*(F.relu(1-(a.var(0)+1e-4).sqrt()).mean()+F.relu(1-(b.var(0)+1e-4).sqrt()).mean())
    def covariance(z):
        z=z-z.mean(0);c=z.T@z/(len(z)-1);return (c.square().sum()-c.diagonal().square().sum())/z.shape[1]
    cov=covariance(a)+covariance(b)
    return 25*invariance+25*variance+cov
@torch.inference_mode()
def features(m,x):
    m.eval();return torch.cat([F.normalize(m(normalize(b.cuda().float())).float(),dim=1).cpu() for b in x.split(64)])
def probe(bank,labels,query):
    scores,index=(query@bank.T).topk(10,dim=1);votes=torch.zeros(len(query),21)
    votes.scatter_add_(1,labels[index],(scores/.1).exp());return votes.argmax(1)

def main():
    out=begin('origami',Path(__file__));split=read(R/'vision_finetune/results/origami/split.json');classes=read(R/'domain_expansion/origami/class_mapping.json')['class_to_idx']
    fit=[r for r in split if r['role']=='fit'];dev=[r for r in split if r['role']=='development'];evaluation=[r for r in split if r['role']=='evaluation_reused']
    assert not ({r['model_id'] for r in fit}&{r['model_id'] for r in dev} or {r['model_id'] for r in fit}&{r['model_id'] for r in evaluation})
    base=R/'domain_expansion/origami/extracted';initial_path=R/'lego_mad_v2/weights/resnet18-f37072fd.pth';v2=R/'vision_improvement_v2/results/origami'
    prior_path=v2/(read(v2/'comparison.json')['selected']+'.pt')
    dump(out/'previous-lock.json',{str(p.relative_to(R)):sha(p) for p in [initial_path,prior_path,R/'vision_finetune/results/origami/split.json',v2/'comparison.json']})
    for row in split:assert sha(base/row['path'])==row['sha256']
    dump(out/'split.json',split)
    x=images([base/r['path'] for r in fit],256,True);dx=images([base/r['path'] for r in dev],256,True)
    y=torch.tensor([classes[r['label']] for r in fit]);dy=torch.tensor([classes[r['label']] for r in dev])
    initial=torch.load(initial_path,weights_only=True);seed();m=Representation(initial).cuda();before=snapshot(m.encoder)
    opt=torch.optim.AdamW([{'params':m.encoder.parameters(),'lr':2e-5},{'params':m.projector.parameters(),'lr':3e-4}],weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,20,eta_min=1e-6);scaler=torch.amp.GradScaler('cuda')
    history=[];candidates=[];best=-1.;gradient=False;start=time.monotonic()
    for epoch in range(20):
        mode(m);order=torch.randperm(len(x));total=0.;count=0
        for ids in order.split(64):
            if len(ids)<2:continue
            inp=x[ids].cuda().float();opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):a=m(view(inp));b=m(view(inp))
            loss=vicreg(a,b);assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(opt)
            gradient=gradient or bool(m.encoder.layer3[0].conv1.weight.grad.abs().sum()>0)
            torch.nn.utils.clip_grad_norm_(m.parameters(),5);scaler.step(opt);scaler.update();total+=float(loss.detach())*len(ids);count+=len(ids)
        scheduler.step();history.append({'epoch':epoch+1,'ssl_loss':total/count});print('origami',epoch+1,'loss',round(total/count,4),flush=True)
        if epoch+1 in [5,10,20]:
            bank=features(m.encoder,x);ds=features(m.encoder,dx);measure=metrics(dy,probe(bank,y,ds))
            candidates.append({'epoch':epoch+1,'development':measure})
            if measure['macro_f1']>best:best=measure['macro_f1'];saved=snapshot(m.encoder);selected_epoch=epoch+1
            dump(out/'candidates.json',candidates)
    m.encoder.load_state_dict(saved);evidence={**proof(before,m.encoder),'cuda':True,'encoder_gradients_observed':gradient,'seconds':time.monotonic()-start};assert gradient and evidence['changed_encoder_tensors']
    ck=out/'encoder.pt';torch.save({'encoder':saved,'task':'origami visual representation, not fold correctness','trained_epochs':20,'selected_epoch':selected_epoch,'can_advance':False},ck)
    # Fixed neighbor probe on the reused evaluation set; only selected SSL encoder tested.
    ex=images([base/r['path'] for r in evaluation],256,True);ey=torch.tensor([classes[r['label']] for r in evaluation]);reports={};predictions={}
    old=torch.load(prior_path,weights_only=True)['state'];old_encoder={k.removeprefix('encoder.'):v for k,v in old.items() if k.startswith('encoder.')}
    for name,state in [('imagenet',before),('previous_v2_supervised',old_encoder),('self_supervised',saved)]:
        enc=encoder().cuda();enc.load_state_dict(state);bank=features(enc,x);q=features(enc,ex);pred=probe(bank,y,q)
        reports[name]={**metrics(ey,pred),'mean_feature_std':float(q.std(0).mean())};predictions[name]=pred.tolist();del enc
    dump(out/'comparison.json',{'task':'fixed kNN finished-shape probe of representation; NOT wrong-fold detection','selected_epoch':selected_epoch,'fit':len(fit),'development':len(dev),'evaluation':len(evaluation),'metrics':reports,'history':history,'proof':evidence,'checkpoint_sha256':sha(ck),'rows':[{'path':r['path'],'model_id':r['model_id'],'actual':int(ey[i]),**{name:pred[i] for name,pred in predictions.items()}} for i,r in enumerate(evaluation)],'fold_error_metrics':None,'evaluation_reused':True,'can_advance':False})
if __name__=='__main__':main()
