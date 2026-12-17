"""Internal Android inference experiment. The mobile student only segments the assembly.
The PC detector, DINO features and fine verifier remain separate and never run on AWS."""
from audit82 import *
from lab81 import SPLIT,fetch,src,rd,sha,filehash,NS
from sampling25 import seed25,order25,full24,read24
from observe28 import many28
from surface38 import latest28
from concurrent.futures import ThreadPoolExecutor
import torch,torch.nn as nn,torch.nn.functional as F
from safetensors.torch import save,load
import struct,time
M=P/'v84'
PLAN=dict(seed=841763,side=128,public=1400,epochs=7,updates=210,batch=32,lr=.0024,
  architecture='2x2 pixel unshuffle, three stride-two downsampling blocks, two skip-connected decoders, pixel shuffle. Binary soft foreground. RGB only. Export inference as float32 HWIO, fused batch normalization.',
  training='CAD instance union on training OMR, official MobileBrick train silhouettes, synthetic 31146 training or previously unmeasured stages, 44 approved train crops with frozen RF/DINO foreground response. No copying uploaded images to APK. Exclude development and held steps. Inputs in RAM only.',
  evaluation='Select mean of public camera silhouette IoU, OMR pixel IoU and training-independent dev views of the manual. No step supervision on hold. Teacher accuracy is not ground truth. No use of blind split to select.',
  immutable='Audit-v82, previous catalog, connected manual and pre-existing product roles retained. This model cannot issue approval on its own.')
def new84(path,raw):
    assert path.resolve()==path and path.is_relative_to(P)and path.relative_to(P).parts[0]in ('v84','v85','v86','v87','v88','v89')
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert filehash(path)==sha(raw)
    else:
        with path.open('xb')as f:f.write(raw)
def json84(path,obj):new84(path,json.dumps(obj,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=1).encode())
def unit(cin,cout,k=3,stride=1):
    return nn.Sequential(nn.Conv2d(cin,cout,k,stride,k//2,bias=False),nn.BatchNorm2d(cout),nn.ReLU())
class MaskNet84(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=nn.Sequential(unit(12,12),unit(12,12))
        self.b=nn.Sequential(unit(12,20,stride=2),unit(20,20))
        self.c=nn.Sequential(unit(20,28,stride=2),unit(28,28))
        self.d=nn.Sequential(unit(28,40,stride=2),unit(40,40),unit(40,40))
        self.e=nn.Sequential(unit(68,24),unit(24,24))
        self.f=nn.Sequential(unit(44,16),unit(16,16))
        self.g=nn.Sequential(unit(28,12),nn.Conv2d(12,4,1))
    def forward(self,x):
        def join(u,v):return torch.cat([F.interpolate(u,scale_factor=2,mode='nearest'),v],1)
        x=F.pixel_unshuffle(x*2.-1.,2)
        a=self.a(x);b=self.b(a);c=self.c(b);d=self.d(c)
        e=self.e(join(d,c));f=self.f(join(e,b))
        return F.pixel_shuffle(self.g(join(f,a)),2)
    def layers(self):
        return [*self.a,*self.b,*self.c,*self.d,*self.e,*self.f,*self.g]
def export84(net,path,signature):
    bytes84=bytearray(signature)
    layers=net.layers()
    bytes84+=struct.pack('<i',len(layers))
    for mod in layers:
        c=mod if isinstance(mod,nn.Conv2d)else torch.nn.utils.fusion.fuse_conv_bn_eval(mod[0],mod[1])
        w=c.weight.detach().cpu().numpy().transpose(2,3,1,0)
        b=c.bias.detach().cpu().numpy()
        assert np.isfinite(w).all()and np.isfinite(b).all()
        bytes84+=struct.pack('<iiii',w.shape[0],c.stride[0],w.shape[2],w.shape[3])
        bytes84+=w.astype('<f4').tobytes()+b.astype('<f4').tobytes()
    new84(path,bytes(bytes84))
def thumb84(rgb,mask):
    assert rgb.shape[:2]==mask.shape and rgb.dtype==np.uint8
    size=PLAN['side']
    y,x=mask.shape
    w,h=[max(1,round(q*size/max(y,x)))for q in (x,y)]
    image=np.empty((size,size,4),'u1');image.fill(0)
    y0=(size-h)//2;x0=(size-w)//2
    image[y0:y0+h,x0:x0+w,:3]=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA)
    image[y0:y0+h,x0:x0+w,3]=cv2.resize(mask.astype('f'),(w,h),interpolation=cv2.INTER_AREA).clip(0,255).round().astype('u1')
    return image
def bank84(name,z):
    assert z in ('train','dev')
    if name=='public':
        entries=order25(z);n=PLAN['public']if z=='train'else 160
        for ix in np.linspace(0,len(entries)-1,min(n,len(entries))).astype(int):
            a,j=entries[ix];q=full24(z)[a]['views'][j]
            x=read24(z,a,q,'rgb');m=read24(z,a,q,'fg')
            yield thumb84(x,np.uint8(m>0)*255)
    elif name=='omr':
        for i in range(len(choices39()[z])):
            images=rgb82(z,i);data=answers82(z,i)
            masks=data.observed.reshape(-1,384,384)[data.order]
            for x,m in zip(images,masks,strict=True):yield thumb84(x,np.uint8(m>0)*255)
    elif name=='manual':
        book=P/'v67/views';entries=rd(book/'index.json')['files']
        for key,rec in entries.items():
            if not key.startswith(z+'/'):continue
            stage=key.split('/')[1]
            if stage.startswith('truck-'):
                step=int(stage.split('-')[1])
                if step in SPLIT['hold']or (step in SPLIT['dev'])!=(z=='dev'):continue
            elif (int(stage.split('-')[1])%5==0)!=(z=='dev'):continue
            path=book/(key+'.npz')
            assert filehash(path)==rec['sha']
            with np.load(path,allow_pickle=False)as a:
                for x,m in zip(a['rgb'],a['ids'],strict=True):yield thumb84(x,np.uint8(m>0)*255)
    else:raise ValueError('unknown training pool')
def teacher84():
    # Supervise 44 existing anonymized views in-memory from fixed PC segmentation.
    source=list(fetch('train',labels=False));assert len(source)==44
    x=np.stack([v.x for v in source])
    model=latest28()
    target=many28(model,x)['combined'][:,1].astype('f')
    return np.stack([thumb84(a,cv2.resize(b,(384,384))*255.)for a,b in zip(x,target,strict=True)])
def tables84():
    data={}
    for name in ['public','manual','omr']:
        for z in ['train','dev']:
            arr=np.stack(list(bank84(name,z)))
            assert arr.dtype==np.uint8 and arr.shape[1:]==(128,128,4)
            data[name,z]=arr
            print('bank',name,z,len(arr),'mean fg',round(float(arr[:,:,:,3].mean()/255.),3),flush=True)
    data['soft','train']=teacher84()
    return data
def batch84(banks,rng):
    samples=[]
    for name,n in [('omr',13),('public',8),('manual',8),('soft',3)]:
        arr=banks[name,'train']
        samples.append(arr[torch.randint(len(arr),(n,),device='cuda')])
    data=torch.cat(samples,0).float().permute(0,3,1,2)/255.
    n=len(data);assert n==PLAN['batch']
    if rng.random()<.5:data=data.flip(3)
    data=torch.rot90(data,int(rng.integers(4)),[2,3])
    def r(shape):return torch.rand(shape,device='cuda')
    # Most images retain the complete assembly. A fraction contains cropped objects.
    theta=(r((n,))-.5)*1.55
    scale=.78+.61*r((n,))
    mid=(r((n,2))-.5)*.31
    c=torch.cos(theta)*scale;s=torch.sin(theta)*scale
    a=torch.stack([c,-s,mid[:,0],s,c,mid[:,1]],dim=1).reshape(n,2,3)
    grid=F.affine_grid(a,data.size(),align_corners=False)
    data=F.grid_sample(data,grid,padding_mode='border',align_corners=False)
    x=data[:,:3];m=data[:,3:]
    if rng.random()<.56:
        # Swap backgrounds only from training crops, preserving the physical mask.
        ramp=F.interpolate(r((n,3,2,2)),size=128,mode='bilinear',align_corners=False)
        u=r((n,3,1,1))*.75+.14
        swap=r((n,1,1,1))>.65
        k=F.max_pool2d(m,3,stride=1,padding=1)
        x=torch.where(swap,x*k+(u*.75+ramp*.25)*(1.-k),x)
    x=(x*(.72+.52*r((n,1,1,1)))*(.88+.23*r((n,3,1,1)))+r((n,1,1,1))*.12-.055).clip(0,1)**(.84+.36*r((n,1,1,1)))
    x=(x+torch.randn_like(x)*r((n,1,1,1))*.025).clip(0,1)
    if rng.random()<.18:x=F.avg_pool2d(x,3,1,1)
    return x,m
@torch.no_grad()
def metrics84(net,banks):
    evals={}
    for (name,z),data in banks.items():
        if z!='dev':continue
        rows=[]
        for d in data.split(32):
            x=d.float().permute(0,3,1,2)/255.
            p=net(x[:,:3])>0;truth=x[:,3:]>.50
            iou=(p&truth).sum((1,2,3))/(p|truth).sum((1,2,3)).clip(min=1)
            rows.extend(iou.cpu().tolist())
        evals[name]=dict(n=len(rows),mean=round(float(np.mean(rows)),5),above_75=sum(v>=.75 for v in rows))
    return evals
def train84():
    init82();seed25(PLAN['seed']);assert torch.cuda.is_available()
    banks=tables84()
    dest=M/'foreground'
    counts={k+'-'+z:len(v)for (k,z),v in banks.items()}
    params=dict(recipe=PLAN,data=counts,train=filehash(index82('train')),source=src('mobile84','observe28'))
    json84(dest/'plan.json',params)
    tab={k:torch.as_tensor(v,device='cuda')for k,v in banks.items()}
    del banks
    model=MaskNet84().cuda().to(memory_format=torch.channels_last)
    print('mobile student parameters',sum(p.numel() for p in model.parameters()),flush=True)
    opt=torch.optim.AdamW(model.parameters(),weight_decay=.006)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=PLAN['lr'],total_steps=PLAN['epochs']*PLAN['updates'],pct_start=.12)
    history=[]
    rng=np.random.default_rng(PLAN['seed'])
    start=perf_counter()
    for epoch in range(1,PLAN['epochs']+1):
        model.train();costs=[]
        for i in range(PLAN['updates']):
            x,m=batch84(tab,rng)
            pred=model(x.contiguous(memory_format=torch.channels_last))
            y=pred.sigmoid()
            dice=1-((2*(y*m).sum((1,2,3))+1)/((y+m).sum((1,2,3))+1)).mean()
            edge=F.max_pool2d(m,5,1,2)+F.max_pool2d(-m,5,1,2)
            cost=dice+F.binary_cross_entropy_with_logits(pred,m,weight=1.+edge*1.65)
            opt.zero_grad(set_to_none=True);cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.5,error_if_nonfinite=True)
            opt.step();sched.step()
            costs.append(float(cost.detach()))
        model.eval();metrics=metrics84(model,tab)
        data=save({k:v.cpu().contiguous()for k,v in model.state_dict().items()})
        new84(dest/('mask-%02d.safetensors'%epoch),data)
        mean=round(float(np.mean([d['mean']for d in metrics.values()])),6)
        history.append(dict(epoch=epoch,loss=round(np.mean(costs),6),dev=metrics,score=mean,digest=sha(data)))
        print('mobile mask',epoch,mean,[r['mean']for r in metrics.values()],int(perf_counter()-start),'s',flush=True)
    best=max(history,key=lambda q:q['score'])
    json84(dest/'choice.json',dict(plan=filehash(dest/'plan.json'),choice=best,history=history))
    export84(chosen84(),M/'android/Mask84.bytes',b'RBM4')
def chosen84():
    dest=M/'foreground';sel=rd(dest/'choice.json')['choice']
    b=(dest/('mask-%02d.safetensors'%sel['epoch'])).read_bytes();assert sha(b)==sel['digest']
    net=MaskNet84()
    net.load_state_dict(load(b))
    return net.eval()
if __name__=='__main__':train84()
