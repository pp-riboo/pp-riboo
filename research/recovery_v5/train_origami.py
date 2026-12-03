"""Teacher-anchored partial encoder adaptation with an unchanged epoch-zero control."""
from common import *
import time

@torch.inference_mode()
def features(m,x):
    m.eval();return torch.cat([F.normalize(m(normalize(b.cuda().float())).float(),dim=1).cpu() for b in x.split(64)])
def probe(bank,y,q):
    sc,idx=(q@bank.T).topk(10,dim=1);votes=torch.zeros(len(q),21)
    votes.scatter_add_(1,y[idx],(sc/.1).exp());return votes.argmax(1)
def view(x):
    n=len(x);t=x.new_zeros((n,2,3));a=(torch.rand(n,device=x.device)-.5)*.1;s=.97+.03*torch.rand(n,device=x.device)
    t[:,0,0]=a.cos()*s;t[:,1,1]=a.cos()*s;t[:,0,1]=-a.sin()*s;t[:,1,0]=a.sin()*s;t[:,:,2]=(torch.rand(n,2,device=x.device)-.5)*.02
    x=F.grid_sample(x,F.affine_grid(t,x.shape,align_corners=False),align_corners=False,padding_mode='border')
    return normalize((x*(.95+.1*torch.rand(n,1,1,1,device=x.device))).clamp(0,255))

def main():
    out=begin('origami',Path(__file__));prior=R/'pretraining_v4/results/origami'
    split=read(prior/'split.json');classes=read(R/'domain_expansion/origami/class_mapping.json')['class_to_idx'];base=R/'domain_expansion/origami/extracted'
    fit=[r for r in split if r['role']=='fit'];dev=[r for r in split if r['role']=='development'];test=[r for r in split if r['role']=='evaluation_reused']
    groups=[{r['model_id'] for r in s} for s in [fit,dev,test]];assert not(groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
    v2=R/'vision_improvement_v2/results/origami';teacher_path=v2/(read(v2/'comparison.json')['selected']+'.pt')
    dump(out/'previous-lock.json',{str(p.relative_to(R)):sha(p) for p in [teacher_path,prior/'comparison.json',prior/'encoder.pt',prior/'split.json']});dump(out/'split.json',split)
    for r in split:assert sha(base/r['path'])==r['sha256']
    state=torch.load(teacher_path,weights_only=True)['state'];initial={k.removeprefix('encoder.'):v for k,v in state.items() if k.startswith('encoder.')}
    teacher=encoder().cuda().eval();teacher.load_state_dict(initial);teacher.requires_grad_(False)
    x=images([base/r['path'] for r in fit],256,True);dx=images([base/r['path'] for r in dev],256,True)
    y=torch.tensor([classes[r['label']] for r in fit]);dy=torch.tensor([classes[r['label']] for r in dev])
    targets=features(teacher,x);baseline_dev=metrics(dy,probe(targets,y,features(teacher,dx)));dump(out/'epoch-zero.json',baseline_dev)
    candidates=[];global_best=-1.;best_state=None;start=time.monotonic()
    for lr in [3e-6,1e-5]:
        seed();m=encoder().cuda();m.load_state_dict(initial);m.requires_grad_(False);m.layer4.requires_grad_(True)
        opt=torch.optim.AdamW(m.layer4.parameters(),lr=lr,weight_decay=.0001);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,12,eta_min=lr*.1);scaler=torch.amp.GradScaler('cuda')
        history=[];best=-1.;gradient=False
        for epoch in range(12):
            mode(m);total=0.;order=torch.randperm(len(x))
            for ids in order.split(64):
                inp=x[ids].cuda().float();target=targets[ids].cuda();opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):a=m(view(inp));b=m(view(inp))
                a=F.normalize(a.float(),dim=1);b=F.normalize(b.float(),dim=1)
                loss=(1-.5*((a*target).sum(1)+(b*target).sum(1))).mean()+.1*(1-(a*b).sum(1)).mean()
                assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(opt);gradient=gradient or bool(m.layer4[0].conv1.weight.grad.abs().sum()>0)
                torch.nn.utils.clip_grad_norm_(m.parameters(),1);scaler.step(opt);scaler.update();total+=float(loss.detach())*len(ids)
            scheduler.step();bank=features(m,x);measure=metrics(dy,probe(bank,y,features(m,dx)))
            history.append({'epoch':epoch+1,'loss':total/len(x),'development':measure,'teacher_cosine_drift':float((1-(bank*targets).sum(1)).mean())})
            if measure['macro_f1']>best:best=measure['macro_f1'];selected=epoch+1;local_state=snapshot(m)
            print('origami',lr,epoch+1,'development_f1',round(measure['macro_f1'],4),flush=True)
        m.load_state_dict(local_state);evidence={**proof(initial,m),'cuda':True,'encoder_gradients_observed':gradient,'trainable_block':'layer4'};assert gradient and evidence['changed_encoder_tensors']>0
        for k,v in local_state.items():
            if not k.startswith('layer4.'):assert torch.equal(v,initial[k])
        candidate={'lr':lr,'selected_epoch':selected,'development_macro_f1':best,'proof':evidence,'history':history};candidates.append(candidate)
        if best>global_best:global_best=best;best_state=local_state;selected_candidate=candidate
        dump(out/'candidates.json',candidates);del m
    ck=out/'encoder.pt';torch.save({'encoder':best_state,'task':'teacher-anchored origami features; not fold correctness','can_advance':False},ck)
    promoted=global_best>baseline_dev['macro_f1'];dump(out/'selection.json',{'trained_candidate':selected_candidate,'epoch_zero_development':baseline_dev,'promote_based_on_development':promoted,'seconds':time.monotonic()-start})
    # Only development-selected trained candidate is newly evaluated; fixed controls already existed.
    tx=images([base/r['path'] for r in test],256,True);ty=torch.tensor([classes[r['label']] for r in test]);m=encoder().cuda().eval();m.load_state_dict(best_state)
    bank=features(m,x);q=features(m,tx);pred=probe(bank,y,q);previous=read(prior/'comparison.json')
    assert [r['path'] for r in test]==[r['path'] for r in previous['rows']]
    dump(out/'comparison.json',{'task':'same kNN representation probe; NOT wrong-fold correctness','previous_v4':previous['metrics'],'current':metrics(ty,pred),'selected_lr':selected_candidate['lr'],'selected_epoch':selected_candidate['selected_epoch'],'promote_based_on_development':promoted,'checkpoint_sha256':sha(ck),'proof':selected_candidate['proof'],'rows':[{'path':r['path'],'model_id':r['model_id'],'actual':int(ty[i]),'predicted':int(pred[i])} for i,r in enumerate(test)],'fold_error_metrics':None,'evaluation_reused':True,'can_advance':False})
if __name__=='__main__':main()
