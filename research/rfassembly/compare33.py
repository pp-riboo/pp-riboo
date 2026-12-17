"""Learn evidence of missing surface. Same RF model and surface branch, one separate trainable comparison head."""
from maps33 import *
from dense28 import branch28,Body28,blocks28,make_covers28,region28,unit28,standard28,to_gpu28
from torch import nn
import torch.nn.functional as F
SCHEME33=dict(seed=331095,world=192,source=384,labels=['outside','supported','removed','obstructed','unscored'],
  observation='One RGB photo. Correct CAD rendered independently at a plausible pose. Mask, normals, nominal color (if available), edge and relative depth. Unknown part ownership is not a negative label.',
  exposure='Reflections and roll applied to normals and RGB together. Mild misalignment of the reference (angle, size, center), moving the loss targets with it. Occluding cards are separate from missing slots. Color context dropped in half of training pairs.',
  score='Learn pixel status conditional on the reference. Penalize high foreground false positives and enforce a gap across identical-view training pairs. Do not pass a completed slot because CAD would project there.')
def data33(z):
    assert z in ('train','dev')
    total=0
    for key in ('omr','scan'):
        root=read09(FIELD33/(z+'-'+key+'.json'))
        total+=root['cases']['observations']
    image=np.empty((total,384,384,3),'u1');tags=np.empty((total,192,192),'u1')
    ids=np.empty(total,'i');kinds=np.empty(total,'u1');weight=np.empty(total,'u1')
    ref=np.empty((total,192,192,9),'u1')
    j=0;pos=0;nominal=0;marks=[]
    for key in ('omr','scan'):
        for name,p in survey33(z,key):
            with np.load(p,allow_pickle=False)as d:
                piece=d['fields']
                photo=d['frames'];ns=len(photo);m=len(piece)
                assert ns==len(d['indices'])and m>0
                q=slice(j,j+ns)
                image[q]=photo;tags[q]=d['labels'];kinds[q]=d['kinds'];ids[q]=pos+d['indices']
                ref[pos:pos+m]=piece
                # Nominal color can differ from a generated photo. Randomized palettes never serve as color truth.
                weight[q]=1 if key=='omr'else 2
                if key=='omr':
                    assert ns==m*2 and np.all(kinds[q][::2]==0)and np.all(kinds[q][1::2]==1)
                    assert np.array_equal(ids[q][::2],ids[q][1::2])
                    nominal=j+ns
                marks.append((key,name,j,ns))
                pos+=m;j+=ns
    assert j==total and ids.max()<pos
    return NS(image=image,ids=ids,tags=tags,kinds=kinds,ref=ref[:pos],count=j,rendered=nominal,sets=marks)
def order33(data,epoch,batch,seed=None):
    assert batch%2==0 and data.rendered%2==0
    rng=np.random.default_rng((SCHEME33['seed']if seed is None else seed)+epoch*133)
    pairs=rng.permutation(data.rendered//2)
    scan=rng.permutation(np.arange(data.rendered,data.count))
    if len(scan)%2:scan=np.r_[scan,scan[:1]]
    groups=np.vstack([np.stack([2*pairs,2*pairs+1],1),scan.reshape(-1,2)])
    rng.shuffle(groups)
    groups=groups.reshape(-1)
    return [groups[j:j+batch]for j in range(0,len(groups),batch)]
def sample33(data,index,training=False,jitter=False,force_neutral=False):
    # In pairs the same scene receives the same synthetic distortions. No pixel from the second frame is passed to the network.
    n=len(index)
    image=to_gpu28(data.image[index])/255.
    ref=to_gpu28(data.ref[data.ids[index]])
    labels=torch.as_tensor(data.tags[index],device='cuda')[:,None].float()
    kind=torch.as_tensor(data.kinds[index],device='cuda')
    can=torch.ones((n,1,1,1),device='cuda')
    if training or jitter:
        assert n%2==0
        raw=torch.rand((42,n),device='cuda')
        raw[:,1::2]=torch.where((kind[::2]==0)[None],raw[:,::2],raw[:,1::2])
        fg=(ref[:,8:]>0).float()
        center,radius=region28(fg)
        if training:
            tilt=(raw[0]-.5)*math.tau
            c,s=tilt.cos(),tilt.sin()
            flip=torch.where(raw[1]<.50,-1.,1.)
            u=torch.stack((flip*c,-flip*s,s,c),-1).reshape(n,2,2)
            u=torch.where((raw[2]>.28)[:,None,None],u,torch.eye(2,device='cuda')[None])
            close=(radius.amax(1)*(.94+raw[3]*1.43)).clip(.23,1.21)
            zoom=raw[4]<.38
            scale=torch.where(zoom,close,.78+.43*raw[5])
            offset=torch.where(zoom[:,None],center+(raw[6:8].T-.50)*radius*.52,
                    center*.28+(raw[8:10].T-.50)*.20)
            shift=torch.cat([u*scale[:,None,None],offset[:,:,None]],2)
            card=make_covers28(fg,raw[10:17])
            tone=.08+.86*raw[17:20].T[:,:,None,None]
            color=(raw[20:23].T[:,:,None,None]-.5)*.34+.97
            image=torch.where(F.interpolate(card.float(),size=(384,384),mode='nearest')>.5,tone,image)
            labels=torch.where(card&(labels>0),3.,labels)
            image=F.grid_sample(image,F.affine_grid(shift,image.shape,align_corners=False),align_corners=False)
            image=(image*color+(.10*raw[23]-.045)[:,None,None,None]).clip(0.,1.)
            image=image.pow((.73+.60*raw[24])[:,None,None,None])
            grain=torch.randn_like(image)*((raw[25]**2)*.030)[:,None,None,None]
            image=(image+grain).clip(0.,1.)
            gray=raw[26]<.12
            image=torch.where(gray[:,None,None,None],image.mean(1,keepdim=True),image)
            can=can*((raw[27]>.5)&~gray)[:,None,None,None]
        else:
            u=torch.eye(2,device='cuda')[None].expand(n,-1,-1)
            scale=torch.ones(n,device='cuda')
            offset=torch.zeros_like(center)
        # Small rigid displacement of the expectation only. Tangent perturbations for parts near the crop border.
        a=(raw[28]**1.65)*(raw[29]>.12)if training else torch.full_like(raw[28],.51)
        drift=(raw[30:32].T*2.-1.)*a[:,None]*(.028+.045*radius)
        theta=(raw[32]-.5)*.15*a
        v=torch.stack([theta.cos(),-theta.sin(),theta.sin(),theta.cos()],1).reshape(n,2,2)
        rot=u@v
        adjusted=rot*((1.+(raw[33]-.50)*.11*a)*scale)[:,None,None]
        mat=torch.cat([adjusted,(offset+drift)[:,:,None]],2)
        together=torch.cat([ref,labels],1)
        pos=F.affine_grid(mat,together.shape,align_corners=False)
        shifted=F.grid_sample(together,pos,mode='nearest',align_corners=False)
        ref=shifted[:,:9];labels=shifted[:,9:]
        xy=(ref[:,:2]-127.5).flatten(2)
        ref[:,:2]=torch.bmm(rot.transpose(1,2),xy).view(n,2,192,192)+127.5
        ref[:,:2]=ref[:,:2]*(ref[:,8:]>0)
    if force_neutral:can=can*0
    return image,ref,labels,kind,can
def live33(surface,image):
    # RF feature extractor and v28 are read-only here. The branch sees no camera or renderer labels.
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        rgb=standard28(image)
        hidden=blocks28(surface.net,rgb)
        z=surface.branch(rgb,hidden).float()
        pred=torch.cat([z[:,[0,1,2,6,7]].sigmoid(),unit28(torch.cat([z[:,3:5],F.softplus(z[:,5:6])],1))],1)
    return pred,hidden
def derive33(image,raw,known,observed):
    rgb=F.avg_pool2d(image,2)
    m=(raw[:,8:9]>0).float()
    n=unit28((raw[:,:3]-127.5)*m)
    tone=raw[:,3:6]/255.
    depth=(raw[:,6:7]-128.)*(1./92.)*m
    edges=raw[:,7:8]/255.
    mark=known*m
    visible,entire,covered,line,quality=observed[:,:5].split(1,1)
    front=unit28(observed[:,5:])
    angle=(n*front).sum(1,keepdim=True)*visible*m
    edgegap=edges-F.max_pool2d(line,5,1,2)
    def chrome(a):
        lum=a.mean(1,keepdim=True)
        return (a-lum)/(.28+lum)
    transitions=(chrome(tone)-chrome(rgb))*mark
    bright=(tone.mean(1,keepdim=True)-rgb.mean(1,keepdim=True))*mark
    read=(rgb-.45)*2.
    residual=visible-m
    # Mean absolute fine gradient, independent of hue.
    bounds=F.max_pool2d(rgb,3,1,1)+F.max_pool2d(-rgb,3,1,1)
    pix=bounds.mean(1,keepdim=True).clip(0.,1.)
    return torch.cat([read,observed,front*visible,n,m,depth,edges,angle,residual,edgegap,pix,mark,transitions,
                       (tone-.45)*2.*mark,bright,quality*(1.-angle)*m,(1.-covered)*(1.-visible)*m],1)
class Compare33(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=branch28(34,32,3)
        self.halfblock=nn.Sequential(branch28(32,48,3,2),Body28(48))
        self.mid=nn.Sequential(branch28(48,72,3,2),Body28(72),Body28(72))
        self.high=branch28(72,96,3,2)
        self.dino=branch28(1024,48,1)
        self.combine=nn.Sequential(branch28(144,128,1),Body28(128),Body28(128))
        self.up48=nn.Sequential(branch28(200,72,1),Body28(72))
        self.up96=nn.Sequential(branch28(120,48,1),Body28(48))
        self.up192=nn.Sequential(branch28(80,32,1),branch28(32,32,3),nn.Conv2d(32,3,1))
    def forward(self,pixels,h):
        def add(a,b):return torch.cat([F.interpolate(a,size=b.shape[2:],mode='bilinear',align_corners=False),b],1)
        x=self.base(pixels)
        y=self.halfblock(x)
        z=self.mid(y)
        s=self.high(z)
        w=self.combine(add(self.dino(h),s))
        a=self.up48(add(w,z))
        b=self.up96(add(a,y))
        return self.up192(add(b,x)).float()
def readout33(head,image,ref,known,observed,h):
    pixels=derive33(image,ref,known,observed)
    assert pixels.size(1)==34 and observed.shape[1]==8,pixels.shape
    with torch.autocast('cuda',dtype=torch.bfloat16):p=head(pixels,h)
    return p
def avg33(values,m):
    a=(values*m).sum((1,2,3));b=m.sum((1,2,3))
    return a/b.clamp_min(1.)
def slot_average33(values,raw,count=256):
    indices=raw[:,8:9].long().flatten(1)
    zeros=torch.zeros(len(values),count,device=values.device)
    total=zeros.scatter_add(1,indices,values.flatten(1))
    number=zeros.scatter_add(1,indices,torch.ones_like(values).flatten(1))
    return total/number.clamp_min(1),number
def objective33(z,g,raw,kinds):
    present=(g==1).float()
    lost=(g==2).float()
    cover=(g==3).float()
    relevant=(present+lost+cover)
    foreground=(raw[:,8:9]>0).float()
    prediction=z.softmax(1)
    risk=prediction[:,1:2]
    q=z.log_softmax(1).clip(-14.,0.)
    # Normalize within each object and class. Hidden, unassigned pixels never train a missing response.
    a=avg33(-q[:,0:1],present)
    b=avg33(-q[:,1:2],lost)
    c=avg33(-q[:,2:3],cover)
    count=lost.sum((1,2,3))
    confidence=(count/12.).clip(.0,1.).sqrt()
    base=(a+.96*b*confidence+.64*c).mean()
    # The upper tail of a clean part matters more than the large, easy center of the same face.
    err=(risk*(present+.83*cover)).flatten(1)
    hard=err.topk(48,1).values.square().mean()
    vr=risk*relevant
    overlap=(2.*(vr*lost).sum((1,2,3))+1.)/((vr+lost).sum((1,2,3))+1.)
    dice=((1.-overlap)*confidence).mean()
    # Real scans may span multiple unlabelled or partial pieces, so use the group only for the dense loss.
    slots,n=slot_average33(risk*relevant,raw)
    gold,_=slot_average33(lost,raw)
    ok,_=slot_average33(present+cover,raw)
    grade=((n>=5.)&(n<65537.)&(torch.arange(256,device=g.device)[None]>0)&(kinds<2)[:,None]).float()
    poor=(slots*(ok>.70)*grade).amax(1)
    make=((1.-slots)*(gold>.50)*grade).amax(1)
    unit=(poor.square()+make.square()).mean()
    # Directly contrast frames with identical camera/lighting and a single removal, only when the changed area remains visible.
    valid=(kinds[::2]==0)&(count[1::2]>=3.)
    dif=avg33(risk[1::2]-risk[::2],lost[1::2])
    pair=(F.relu(.56-dif).square()*valid).sum()/valid.sum().clamp_min(1)
    # A high response outside the reference is always ineligible, independently of the loss.
    total=base+.46*hard+.46*dice+.40*unit+.46*pair
    return total,torch.stack([total,base,hard,dice,unit,pair]).detach()
def sanity33():
    cv2.setNumThreads(1);torch.set_num_threads(2);seed25(SCHEME33['seed'])
    g=projected33('dev',2)
    data=NS(**dict(g,image=g['frames'],ref=g['fields'],ids=g['indices'],tags=g['labels']))
    x,r,y,k,known=sample33(data,np.arange(12),True)
    system=latest28();net=Compare33().cuda()
    v,token=live33(system,x)
    raw=readout33(net,x,r,known,v,token)
    loss,s=objective33(raw,y,r,k)
    loss.backward()
    assert torch.isfinite(s).all()and all(p.grad is not None and torch.isfinite(p.grad).all()for p in net.parameters())
    assert all(p.grad is None for p in system.net.parameters())
    print('sanity',s.tolist(),sum(p.numel()for p in net.parameters()),'memory ceiling',torch.cuda.max_memory_allocated()>>20,flush=True)
if __name__=='__main__':sanity33()
