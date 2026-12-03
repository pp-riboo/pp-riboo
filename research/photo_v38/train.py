"""Shared photo/render correspondence CNN, not a product-specific classifier."""
import os,sys,json,time,hashlib
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
AREA=Path(__file__).resolve().parent;PROJECT=AREA.parents[1];OUT=AREA/'results';OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(PROJECT/'research/alignment_v26'))
from train26 import LocalDescriptor,sample,correspondence_loss,dense_direction,evaluate,setup,train_mode,snapshot
import torch,numpy as np
import torch.nn.functional as F
PARENT=PROJECT/'research/alignment_v26'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2),encoding='utf-8')
def warp(q,mask,xy,generator):
    """Known 2D affine nuisance, with the exact same transform on labels/mask."""
    b,_,h,w=q.shape;device=q.device
    rand=lambda *s:torch.rand(*s,generator=generator,device=device)
    angle=(rand(b)-.5)*.7;scale=.85+.3*rand(b);a=scale*angle.cos();c=scale*angle.sin()
    H=torch.eye(3,device=device).repeat(b,1,1);H[:,0,0]=a;H[:,0,1]=-c;H[:,1,0]=c;H[:,1,1]=a
    H[:,0,2]=111.5*(1-a+c)+(rand(b)-.5)*18;H[:,1,2]=111.5*(1-a-c)+(rand(b)-.5)*18
    transformed=torch.cat([xy,torch.ones_like(xy[:,:,:1])],-1)@H.transpose(1,2)
    valid=(transformed[:,:,:2]>=2).all(-1)&(transformed[:,:,:2]<=221).all(-1)
    for i in range(b):
        if valid[i].sum()<64:H[i]=torch.eye(3,device=device);transformed[i,:,:2]=xy[i];valid[i]=True
    yy,xx=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
    grid=torch.stack([xx,yy,torch.ones_like(xx)],-1).float().flatten(0,1)[None].expand(b,-1,-1)@torch.linalg.inv(H).transpose(1,2)
    grid=grid[:,:,:2].reshape(b,h,w,2)/223*2-1
    out=F.grid_sample(q,grid,align_corners=True,padding_mode='border')
    mm=F.grid_sample(mask[:,None].float(),grid,mode='nearest',align_corners=True)[:,0]
    return out,mm,transformed[:,:,:2],valid
def batch(data,ids,gen,aug):
    q=data['query'][ids].cuda().float();r=data['reference'][ids].cuda().float();qm=data['qmask'][ids].cuda();rm=data['rmask'][ids].cuda();qx=data['query_xy'][ids].cuda();rx=data['reference_xy'][ids].cuda()
    valid=torch.ones(qx.shape[:2],device='cuda',dtype=torch.bool)
    if aug:
        q,qm,qx,valid=warp(q,qm,qx,gen)
        gain=.65+.7*torch.rand(len(ids),1,1,1,device='cuda',generator=gen)
        noise=torch.randn(q.shape,device='cuda',generator=gen)*4
        q=(q*gain+noise).clamp(0,255)
    return q,r,qm,rm,qx,rx,valid
@torch.no_grad()
def measure(model,data,rows,ids,stress):
    model.eval();gen=torch.Generator(device='cuda').manual_seed(3802);scores=[]
    for start in range(0,len(ids),8):
        ii=ids[start:start+8];q,r,qm,rm,qx,rx,valid=batch(data,ii,gen,stress);fq,fr=model(torch.cat([q,r])).chunk(2)
        ss=F.normalize(sample(fq,qx),dim=-1)@fr.flatten(2);mask=F.interpolate(rm[:,None].float(),fr.shape[-2:],mode='nearest').flatten(2)
        k=ss.masked_fill(mask<.5,-2).argmax(-1);pred=torch.stack([k%fr.shape[-1],k//fr.shape[-1]],-1)*223/(fr.shape[-1]-1)
        err=(pred-rx).norm(dim=-1)
        for j,i in enumerate(ii):scores.append(dict(object=rows[i]['sequence'],kind=rows[i]['kind'],pck8=float((err[j][valid[j]]<=8).float().mean())))
    near=[r for r in scores if r['kind']=='near'];objects=sorted({r['object'] for r in near})
    return dict(near_pck8=float(np.mean([np.mean([r['pck8'] for r in near if r['object']==o]) for o in objects])),objects=len(objects),pairs=len(scores))
def main():
    setup();assert torch.cuda.is_available() and not (OUT/'frozen.json').exists();torch.manual_seed(3801)
    d=torch.load(PARENT/'cache/pairs.pt',weights_only=True,mmap=True);rows=json.loads((PARENT/'source/pair-records.json').read_text());tr=[i for i,r in enumerate(rows) if r['split']=='train'];dv=[i for i,r in enumerate(rows) if r['split']=='dev']
    assert not {rows[i]['sequence'] for i in tr}&{rows[i]['sequence'] for i in dv}
    m=LocalDescriptor().cuda();m.load_state_dict(torch.load(PARENT/'results/local.pt',weights_only=True)['state']);initial=snapshot(m)
    before={k:measure(m,d,rows,dv,k=='perturbed') for k in ['clean','perturbed']};write(OUT/'before.json',before);print('BEFORE',before,flush=True)
    opt=torch.optim.AdamW(m.parameters(),lr=1e-5,weight_decay=1e-4);gen=torch.Generator(device='cuda').manual_seed(3801);rng=np.random.default_rng(3801);history=[];best=-1;steps=0;t0=time.monotonic()
    for epoch in range(1,13):
        train_mode(m);losses=[];order=rng.permutation(tr)
        for start in range(0,len(order),12):
            ids=order[start:start+12].tolist();q,r,qm,rm,qx,rx,valid=batch(d,ids,gen,steps%3!=0)
            selected=[]
            for v in valid:
                inds=torch.where(v)[0];selected.append(inds[torch.randperm(len(inds),device='cuda',generator=gen)[:64]])
            ix=torch.stack(selected);qx=qx.gather(1,ix[:,:,None].expand(-1,-1,2));rx=rx.gather(1,ix[:,:,None].expand(-1,-1,2));a,b=m(torch.cat([q,r])).chunk(2)
            loss=.25*correspondence_loss(a,b,qx,rx)+.5*(dense_direction(a,b,qx,rx,rm)+dense_direction(b,a,rx,qx,qm))
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();steps+=1;losses.append(float(loss.detach()))
        metrics={k:measure(m,d,rows,dv,k=='perturbed') for k in ['clean','perturbed']};score=.3*metrics['clean']['near_pck8']+.7*metrics['perturbed']['near_pck8'];history.append(dict(epoch=epoch,loss=float(np.mean(losses)),metrics=metrics));write(OUT/'history.json',history)
        if score>best:best=score;torch.save(dict(state=snapshot(m),epoch=epoch,metrics=metrics),OUT/'local.pt')
        print('EPOCH',epoch,metrics,flush=True)
    torch.save(dict(state=snapshot(m),epoch=12),OUT/'last.pt');ck=torch.load(OUT/'local.pt',weights_only=True)
    write(OUT/'training-proof.json',dict(device=torch.cuda.get_device_name(),train_objects=len({rows[i]['sequence'] for i in tr}),dev_objects=len({rows[i]['sequence'] for i in dv}),train_pairs=len(tr),dev_pairs=len(dv),parameters=sum(p.numel() for p in m.parameters()),optimizer_steps=steps,changed_tensors=sum(v.is_floating_point() and not torch.equal(v,initial[k]) for k,v in ck['state'].items()),seconds=round(time.monotonic()-t0,2),parent_sha256=sha(PARENT/'results/local.pt'),backbone_finetuned=True,generated_images_used_for_training=False,app_applied=False))
    write(OUT/'frozen.json',dict(model_sha256=sha(OUT/'local.pt'),source_sha256=sha(Path(__file__)),protocol_sha256=sha(AREA/'protocol.json'),selected_epoch=ck['epoch'],development=ck['metrics'],no_independent_real_test=True,assembly_error_assessed=False,auto_alignment_approved=False))
if __name__=='__main__':main()
