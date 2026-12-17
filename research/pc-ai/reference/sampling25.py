"""Sparse mobile masks, rendered assemblies and complete replay masks. All labels refer to exposed pixels."""
from render25 import *
from proposals21 import *
from collections import deque
def seed25(seed=SEED25):
    init20();random.seed(seed);torch.manual_seed(seed);np.random.seed(seed)
    assert rf21.version('rfdetr')=='1.13.2'
def order25(z):
    assert z in ('train','dev')
    return [(n,j)for n,g in full24(z).items()for j,q in enumerate(g['views'])if q['labels']]
def mobile25(split,n,j):
    q=full24(split)[n]['views'][j]
    pix,ids,full=[read24(split,n,q,k) for k in ('rgb','id','fg')]
    assert hashlib.sha256(pix.tobytes()).hexdigest()==q['frame']
    assert not np.any((ids>0)&(full==0))
    good=np.int32([i['i']for i in q['labels']])
    return pix,ids,full,good
def target25(im,m,keys,fg=None,limit=30):
    m=np.ascontiguousarray(m,dtype='u1')
    assert m.shape==(384,384)and im.shape==(384,384,3)
    nums=[];boxes=[]
    cnt=np.bincount(m.ravel(),minlength=256)
    for k in keys:
        if cnt[k]<limit:continue
        x,y,w,h=cv2.boundingRect(np.uint8(m==k))
        if min(w,h)<3:continue
        nums.append(int(k));boxes.append([(x+w*.5)/384.,(y+h*.5)/384.,w/384.,h/384.])
    if not nums:return None
    labels=np.int64(nums)
    unassigned=None
    if fg is not None:
        covered=np.zeros(256,'u1');covered[labels]=1
        unassigned=((fg>0)&(covered[m]==0)).astype('u1')
        unassigned=cv2.dilate(unassigned,np.ones((5,5),'u1'))
        # Avoid excluding pixels of reliable parts from the duplicate penalty.
        unassigned[cv2.erode(covered[m],np.ones((3,3),'u1'))>0]=0
    return dict(rgb=np.ascontiguousarray(im),mask=m,numbers=labels,boxes=np.float32(boxes),unassigned=unassigned)
def photo25(rgb,rng,sim=False):
    ans=rgb.astype('f')
    if rng.random()<.88:
        alpha=rng.uniform(.75,1.28);bias=rng.uniform(-19,20)
        ans=(ans*alpha+bias)*rng.uniform(.89,1.12,size=3).astype('f')
    if rng.random()<.35:
        avg=np.sum(ans*np.float32([.299,.587,.114]),axis=-1,keepdims=True)
        ans=avg+rng.uniform(.38,1.36)*(ans-avg)
    if rng.random()<.30:
        light=cv2.resize(rng.normal(0.,.088,(4,4)).astype('f'),(384,384),interpolation=cv2.INTER_CUBIC)
        ans*=np.clip(1.+light,.64,1.37)[:,:,None]
    if rng.random()<.24:ans=cv2.GaussianBlur(ans,(5,5),rng.uniform(.24,1.0))
    if rng.random()<.35:ans+=rng.normal(0.,rng.uniform(.3,5.),(384,384,1)).astype('f')
    return np.clip(ans,0.,255.).astype('u1')
def mobile_example25(n,j,rng,zoom,cache=mobile25):
    rgb,ids,fg,keys=cache('train',n,j)
    h,w=ids.shape;good=None
    for attempt in range(4):
        if attempt==3:
            scale=384./max(h,w);offset=np.array([w/2,h/2]);angle=0.
        else:
            if zoom:
                center=int(rng.choice(keys))
                x,y,b,d=cv2.boundingRect(np.uint8(ids==center))
                side=rng.uniform(.30,.64)*w
                offset=np.float32([x+.5*b,y+.5*d])+rng.uniform(-.19,.19,2)*side
            else:
                side=rng.uniform(.58,1.08)*w
                offset=np.float32([w/2,h/2])+rng.uniform(-.138,.138,2)*w
            scale=384./side;angle=float(rng.uniform(-28,28)+rng.integers(4)*90.)
        aff=cv2.getRotationMatrix2D(tuple(map(float,offset)),angle,scale)
        aff[:,2]+=192.-offset
        if rng.random()<.5:aff[0]=np.float64([0,0,384])-aff[0]
        m=cv2.warpAffine(ids,aff,(384,384),flags=0);full=cv2.warpAffine(fg,aff,(384,384),flags=0)
        u=cv2.warpAffine(rgb,aff,(384,384),borderValue=(128,128,128))
        good=target25(u,m,keys,full,limit=32 if attempt<3 else 10)
        if good is not None:break
    assert good is not None
    good['rgb']=photo25(good['rgb'],rng)
    return good
def cad_example25(index,rng,z='train',jitter=True):
    item,record,i,j=cad25(z)[index]
    im,m=readcad25(z,record,i,j)
    ids=np.asarray([k for k,p in enumerate(record['visible'],1)if p>0])
    u=cv2.resize(im,(384,384),interpolation=cv2.INTER_AREA)
    a=cv2.resize(m,(384,384),interpolation=cv2.INTER_NEAREST_EXACT)
    if jitter:
        if rng.random()<.5:a=a[:,::-1];u=u[:,::-1]
        u=photo25(u,rng,True)
    q=target25(u,a,ids,limit=30)
    assert q is not None
    return q
def samples25():
    mobile=order25('train')
    old_a=samples02('train')[0];old_b=new21('train')
    return mobile,old_a,old_b
def index25(m,old_a,old_b,seed):
    rng=np.random.default_rng(seed)
    # Two randomized views per real camera. Retain all CAD poses and replay the complete supervised masks.
    pool=[('real',i,z)for i in range(len(m))for z in (0,1)]
    pool+=[('render',i,0)for i in range(len(cad25('train')))]
    pool+=[('replay',i,0)for i in range(len(old_a))]
    pool+=[('spread',int(i),0)for i in rng.permutation(len(old_b))[:640]]
    rng.shuffle(pool)
    return [(kind,i,z,int(rng.integers(1<<30)))for kind,i,z in pool]
def replay25(s,rng):
    im=s['rgb'];m=s['mask'];b=s['boxes'].copy()
    if rng.random()<.5:
        im=im[:,::-1];m=m[:,::-1];b[:,0]=1.-b[:,0]
    return dict(rgb=photo25(im,rng),mask=np.ascontiguousarray(m),boxes=b,numbers=s['numbers'],unassigned=None)
def take25(data,row):
    m,a,b=data
    kind,i,z,seed=row;rng=np.random.default_rng(seed)
    if kind=='real':return mobile_example25(*m[i],rng,z)
    if kind=='render':return cad_example25(i,rng)
    return replay25((a if kind=='replay'else b)[i],rng)
def batch25(group):
    images=rf21.normalize([s['rgb']for s in group]);labels=[];unknown=[]
    for s in group:
        assert 0<len(s['numbers'])<=100
        mats=torch.from_numpy(s['mask']).cuda()[None]==torch.from_numpy(s['numbers']).cuda()[:,None,None]
        labels.append(dict(labels=torch.zeros(len(mats),dtype=torch.long,device='cuda'),
             boxes=torch.from_numpy(s['boxes']).cuda(),masks=mats))
        unknown.append(s['unassigned']if s['unassigned']is not None else np.zeros((384,384),'u1'))
    return images,labels,torch.from_numpy(np.stack(unknown)).cuda().bool()
def anonymous25(indices,boxes,hidden):
    # Samples from the center and four inner corners. An unmatched query on unannotated foreground is not a background example.
    b,n=boxes.shape[:2];device=boxes.device
    uv=boxes[:,:,:2].detach().float();r=boxes[:,:,2:].detach().float()
    shift=r.new_tensor([[0.,0.],[.25,.25],[.25,-.25],[-.25,-.25],[-.25,.25]])
    xy=((uv[:,:,None,:]+r[:,:,None,:]*shift)*384).long().clamp(0,383)
    seen=hidden[torch.arange(b,device=device)[:,None,None],xy[...,1],xy[...,0]]
    ignore=seen[:,:,0]|(seen.sum(-1)>=2)
    for i,(ix,_)in enumerate(indices):ignore[i,ix]=False
    return ignore
class Sparse25:
    """Replace just the valid classification sites of a local SetCriterion instance. No library file is edited."""
    def __init__(self,criterion):
        self.base=criterion;self.normal=criterion.loss_labels
        self.hidden=None;self.calls=0
        self.base._can_batch_detection_losses=lambda *a:False
        self.base.loss_labels=self.masked
    def masked(self,outputs,targets,indices,num_boxes,**kwargs):
        self.calls+=1
        hide=anonymous25(indices,outputs['pred_boxes'],self.hidden)
        logits=outputs['pred_logits'].masked_fill(hide[...,None],-24.)
        return self.normal(dict(outputs,pred_logits=logits),targets,indices,num_boxes,**kwargs)
    def __call__(self,pred,gold,hidden):
        self.hidden=hidden;self.calls=0
        terms=self.base(pred,gold)
        assert self.calls==1+len(pred.get('aux_outputs',[]))+int('enc_outputs'in pred)
        self.hidden=None
        loss=sum(v*self.base.weight_dict[k]for k,v in terms.items()if k in self.base.weight_dict)
        return loss,terms
def unit25():
    h=torch.zeros(2,384,384,dtype=torch.bool,device='cuda');h[0,170:220,170:220]=True
    boxes=torch.tensor([[[.5,.5,.1,.1],[.5,.5,.12,.12],[.1,.2,.2,.2]]]*2,device='cuda')
    keep=[(torch.as_tensor([1]),torch.as_tensor([0]))for i in range(2)]
    ignore=anonymous25(keep,boxes,h)
    assert ignore.tolist()==[[True,False,False],[False,False,False]]
    a=torch.randn(2,3,1,device='cuda',requires_grad=True)
    a.masked_fill(ignore[...,None],-24.).sum().backward()
    assert torch.equal(a.grad[...,0],(~ignore).float())
    print('sparse positive and negative derivative test OK')
if __name__=='__main__':
    seed25();unit25()
    data=samples25();o=index25(*data,SEED25)
    print(len(o),Counter(i[0]for i in o))
    u=[take25(data,a)for a in o[:8]]
    net,_=shared21()
    _,criterion=rf21.model(START21/'detector.safetensors')
    loss=Sparse25(criterion)
    net.net.train();net.net.backbone.eval()
    im,g,hide=batch25(u)
    print('sample',im.shape,[len(t['labels'])for t in g],hide.float().mean().item())
    with torch.autocast('cuda',dtype=torch.bfloat16):
        pred=net.net(im)
        val,t=loss(pred,g,hide)
    val.backward()
    assert torch.isfinite(val)and net.net.backbone[0].encoder.training==False
    print('native RF forward/backward',float(val.detach()),loss.calls,round(torch.cuda.max_memory_allocated()/2**30,2))
