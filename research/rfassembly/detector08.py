"""Continue RF-DETR-Seg Small incl. DINOv2. Match frozen 04 projected backbone tokens."""
from train import *
from train04 import samples02 as old,prior_samples
from rfdetr.utilities.tensors import nested_tensor_from_tensor_list
J=P/'v08'
opts=read(A/'protocol08.json')
def extra(cats):
    out=[];tags=[]
    root=A.parent/'external_v18'
    for rec in read(root/'source/mad-acquisition.json')['records']:
        cat=rec['source'].split('/')[1]
        if cat not in cats:continue
        assert '/good/' in rec['source'] and rec['path'].startswith('public/mad/MAD-Real/')
        p=(root/rec['path']).resolve()
        assert p.is_relative_to(root) and sha(p)==rec['sha256']
        rgb=cv2.imread(str(p),cv2.IMREAD_REDUCED_COLOR_4)[:,:,::-1]
        out.append(cv2.resize(rgb,(384,384),interpolation=cv2.INTER_AREA))
        tags.append((cat,rec['source'].split('/')[2],rec['sha256']))
    return out,tags
from frames04 import V
def get08():
    lock=read(J/'detector.json');p=J/'detector.safetensors'
    assert sha(p)==lock['sha256'] and lock['plan']==sha(A/'protocol08.json')
    return model(p)[0].eval()
def main():
    seed()
    assert not (J/'detector.json').exists()
    enc=RFDETRSegSmallConfig(num_classes=1,group_detr=GROUPS,device='cuda',pretrain_weights=str(PRE)).encoder
    assert enc==opts['encoder'],enc
    path=V/read(V/'freeze.json')['checkpoint']
    assert sha(path)==opts['base']
    real,info=old('train')
    assert info['content']==read(V/'setup.json')['training']['content']
    tr=real
    add,tags=extra(['Bear','Puppy','Turtle'])
    assert len(add)==151 and len(set(t[2] for t in tags))==151
    dv=old('dev')[0];comet=load('dev')[0];stable=prior_samples('dev')[0]
    assert set(q['image_digest'] for q in tr).isdisjoint(q['image_digest'] for q in dv+comet+stable)
    student,crit=model(path)
    teacher=model(path)[0].backbone.eval().requires_grad_(False)
    torch.manual_seed(opts['seed']);np.random.seed(opts['seed']);random.seed(opts['seed'])
    low=[];high=[]
    prefix='backbone.0.encoder.'
    for n,p in student.named_parameters():
        if n.startswith(prefix):
            enabled=any('.layer.'+str(i)+'.' in n for i in (9,10,11)) or '.layernorm.' in n
            p.requires_grad_(enabled)
            if enabled:low.append(p)
        elif p.requires_grad:high.append(p)
    opt=torch.optim.AdamW([dict(params=k,lr=v) for k,v in zip([low,high],opts['lr'])],weight_decay=.0001)
    initial={n:p.detach().cpu().clone() for n,p in student.named_parameters() if p.requires_grad}
    assert sum(p.numel() for p in low)==5326464
    B=4;steps=0;epochs=opts['epochs'];total=math.ceil(len(tr)/B)*epochs
    history=[];best=None
    print('cuda',enc,'train',len(tr),'steps',total,flush=True)
    for epoch in range(1,epochs+1):
        student.train()
        for layer in student.modules():
            if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm):layer.eval()
        extra_order=np.random.permutation(len(add))
        losses=[];align=[];seen=[]
        handle=student.backbone.register_forward_hook(lambda mod,x,out:seen.append((x[0],out[0][0].tensors)))
        order=np.random.permutation(len(tr))
        for j in range(0,len(tr),B):
            steps+=1
            factor=min(1,steps/30)*(.2+.8*.5*(1+math.cos(math.pi*steps/total)))
            for group,lr in zip(opt.param_groups,opts['lr']):group['lr']=lr*factor
            x,tgt=batch([tr[i] for i in order[j:j+B]])
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=student(x)
                terms=crit(out,tgt)
                task=sum(v*crit.weight_dict[k] for k,v in terms.items() if k in crit.weight_dict)
                nested,tokens=seen.pop()
                with torch.no_grad():oldtokens=teacher(nested)[0][0].tensors.float()
            assert 'loss_mask_dice' in terms
            kd=(1-F.cosine_similarity(oldtokens,tokens.float(),dim=1)).mean()
            # Second forward on all additional real normals: RGB nuisance invariance, no fake masks.
            clean=normalize([add[extra_order[(j//4+k)%len(add)]] for k in range(2)])
            noisy=clean*torch.empty(2,3,1,1,device='cuda').uniform_(.84,1.15)+torch.randn(2,3,1,1,device='cuda')*.12
            noisy=noisy+torch.randn_like(noisy)*.04
            with torch.autocast('cuda',dtype=torch.bfloat16):
                with torch.no_grad():ref=teacher(nested_tensor_from_tensor_list(clean))[0][0].tensors.float()
                current=student.backbone(nested_tensor_from_tensor_list(noisy))[0][0].tensors.float()
                seen.pop()
            invariant=(1-F.cosine_similarity(current,ref,dim=1))[:,4:28,4:28].mean()
            loss=task+opts['feature_kd']*kd+3*invariant
            loss.backward()
            if steps==1:assert any(p.grad is not None and p.grad.abs().sum().item()>0 for p in low)
            torch.nn.utils.clip_grad_norm_(low+high,.1,error_if_nonfinite=True)
            opt.step();losses.append(loss.item());align.append(kd.item())
            if steps==1 or steps%100==0:print('update',steps,round(loss.item(),3),round(kd.item(),5),flush=True)
            del out,terms,loss,task,kd,oldtokens
        handle.remove()
        scores=[validate(student,a,[.35])[.35] for a in (dv,comet,stable)]
        value=sum(x['f1']*w for x,w in zip(scores,[.5,.25,.25]))
        change=[n for n,p in student.named_parameters() if n in initial and not torch.equal(p.detach().cpu(),initial[n])]
        dino=[n for n in change if n.startswith(prefix)]
        assert len(change)>len(dino)>0 and all(any('.layer.'+str(i)+'.' in n for n in dino) for i in (9,10,11))
        row=dict(epoch=epoch,loss=float(np.mean(losses)),feature_kd=float(np.mean(align)),updated=len(change),
            dino_updated=len(dino),dev=scores,utility=value)
        history.append(row)
        print('dev',epoch,round(value,5),len(dino),[q['f1'] for q in scores],flush=True)
        if best is None or best['utility']<value:
            best=row
            save_file({n:p.detach().cpu().contiguous().clone() for n,p in student.state_dict().items()},str(J/'detector.safetensors'))
    save(J/'detector.json',dict(history=history,selected=best,encoder=enc,steps=steps,replay=len(real),extra_normal=len(add),
         dino_parameters=sum(p.numel() for p in low),trainable=sum(v.numel() for v in initial.values()),
         plan=sha(A/'protocol08.json'),code=sha(A/'detector08.py'),parent=sha(path),extra_source=sha(A.parent/'external_v18/source/mad-acquisition.json'),
         sha256=sha(J/'detector.safetensors')))
if __name__=='__main__':main()
