"""Optional intact-photo retrieval, no fine-tuning for the inspected product. Always exclude the query source."""
from register09 import *
from detail09 import full_resolution
from align09 import read_pose,scenes
from occlusion09 import load_meta
from field09 import observable9
class IntactBank:
    def __init__(self,reference):
        self.bank=reference
        self.box=photo_box(reference[:,0])
        g=self.box[:,None,None,:2]+self.box[:,None,None,2:]*grid9(32)*1.22
        lib=relative_color(sample9(reference,g))
        self.mask=lib[:,0].flatten(1)
        self.rgb=lib[:,1:].flatten(2)
        self.power=self.rgb.square().sum(1)*self.mask
        self.col=(self.rgb*self.mask[:,None]).flatten(1)
    def coarse(self,obs,keep,box,allowed):
        offsets=gpu9([[x*s,y*s,s] for s in (.87,1.,1.16,1.4,1.8,2.3)
                for x in (-.5,-.25,-.10,0,.10,.25,.5) for y in (-.5,-.25,-.10,0,.10,.25,.5)])
        local=offsets[:,None,None,:2]+grid9(32)[None]*1.22*offsets[:,None,None,2:]
        allobs=torch.cat([obs,keep],1)
        fg=(obs[:,:1]*keep).sum((1,2,3))
        values=[]
        for j in range(0,len(offsets),36):
            sl=slice(j,j+36)
            n=len(offsets[sl])
            q=box[:,None,None,None,:2]+box[:,None,None,None,2:]*local[sl]
            a=sample9(allobs,q.flatten(1,2)).view(len(obs),5,n,32,32).transpose(1,2).reshape(-1,5,32,32)
            z=relative_color(a[:,:4])
            f=a[:,4].flatten(1)
            m=z[:,0].flatten(1)*f;c=z[:,1:].flatten(2)
            inx=m@self.mask.T;area=f@self.mask.T
            count=fg[:,None]*((32/obs.shape[-1])/(1.22*box[:,2:]*offsets[None,sl,2])).square()
            color=(m*c.square().sum(1))@self.mask.T+m@self.power.T-2*(m[:,None]*c).flatten(1)@self.col.T
            dice=inx/(.55*count.reshape(-1,1)+.45*area+.01)
            score=dice-.74*color.clamp_min(0)/(inx+.1)-.055*(1-area/self.mask.sum(1).clamp_min(.1)[None])
            values.append(score.view(len(obs),n,-1))
        v,best=torch.cat(values,1).max(1)
        assert allowed.shape==v.shape and (allowed.sum(1)>=2).all()
        ix=v.masked_fill(~allowed,-20.).topk(min(5,len(self.bank)),dim=1).indices
        p=offsets[best.gather(1,ix)]
        return torch.cat([p,torch.zeros_like(p[:,:,:1])],2),ix
    def transform(self,base,box,p,inverse):
        f=p[...,3].deg2rad();c=f.cos();s=f.sin()
        mat=torch.stack([c,-s,s,c],-1).view(*p.shape[:-1],2,2)
        shift=box[...,:2]+box[...,2:]*p[...,:2]
        zoom=p[...,2:3]*box[...,2:]
        if inverse:return (base-shift[...,None,:])@mat/zoom[...,None,:]
        return base@mat.transpose(-1,-2)*zoom[...,None,:]+shift[...,None,:]
    def fit(self,obs,occ,allowed):
        keep=(1-occ).clamp(0,1)
        box=photo_box((obs*keep)[:,0])
        p,ix=self.coarse(obs,keep,box,allowed)
        bank=self.bank[ix.flatten()]
        viewbox=self.box[ix.flatten()]
        g=viewbox[:,None,:2]+viewbox[:,None,2:]*grid9(44).flatten(0,1)*1.18
        t=relative_color(sample9(bank,g.view(-1,44,44,2))).view(len(obs),ix.shape[1],4,44,44)
        allq=torch.cat([obs,keep],1)
        area=(obs[:,:1]*keep).sum((1,2,3))
        dirs=torch.cat([gpu9([[0,0,0,0]]),torch.eye(4,device='cuda'),-torch.eye(4,device='cuda')])
        for k in range(6):
            shift=dirs*gpu9([.078,.078,.075,9])*(.68**k)
            aa=p[:,:,None]+shift
            aa[:,:,:,2].clamp_(.70,3.2)
            uv=self.transform(grid9(44).flatten(0,1)*1.18,box[:,None,None],aa,False)
            q=sample9(allq,uv.view(len(obs),-1,44,2)).view(len(obs),5,-1,44,44).transpose(1,2).reshape(-1,5,44,44)
            vis=q[:,4].view(*aa.shape[:3],44,44)
            q=relative_color(q[:,:4]).view(*aa.shape[:3],4,44,44)
            count=area[:,None,None]*((44/obs.shape[-1])/(1.18*box[:,None,2:]*aa[:,:,:,2])).square()
            ref=t[:,:,None,0]
            both=vis*q[:,:,:,0]*ref
            inter=both.sum((3,4))
            overlap=(ref*vis).sum((3,4))
            dice=inter/(.55*count+.45*overlap+.01)
            dif=(q[:,:,:,1:]-t[:,:,None,1:]).square().sum(3).clamp_max(.55)
            weight=(both*dif).sum((3,4))/(inter+.01)
            val=dice-.74*weight-.055*(1-overlap/ref.sum((3,4)).clamp_min(.1))
            scores,b=val.max(2)
            p=aa.gather(2,b[:,:,None,None].expand(-1,-1,1,4))[:,:,0]
        rank=scores.topk(2,1)
        fi=ix.gather(1,rank.indices)
        par=p.gather(1,rank.indices[:,:,None].expand(-1,-1,4))
        points=self.transform(grid9(96).flatten(0,1),box[:,None],par,True)
        bx=self.box[fi]
        uv=bx[:,:,None,:2]+bx[:,:,None,2:]*points
        layers=sample9(self.bank[fi.flatten()],uv.view(-1,96,96,2)).view(len(obs),2,4,96,96)
        return layers,rank.values,fi
@torch.no_grad()
def ref_batch(banks,obs,covers,choices):
    bank=IntactBank(banks)
    valid=torch.as_tensor(choices,device='cuda',dtype=torch.bool)
    out=[bank.fit(q,m,k) for q,m,k in zip(obs.split(10),covers.split(10),valid.split(10))]
    return [torch.cat(w) for w in zip(*out)]
def ref_mad(name):
    split=name.split('-')[0]
    ims,rows=scenes(split)
    originals=read_pose(split)['obs']
    if name==split:
        return originals,[(cat,refs) for i,refs,y,cat,m in rows]
    meta=load_meta(name)[0]
    needed=[]
    for r in meta:
        i,refs,y,cat,m=rows[r['pair']]
        assert i==r['original'] and r['category']==cat
        permit=[j for j in refs if j not in (r['original'],r.get('reference',-1))]
        needed.append((cat,permit))
    return originals,needed
@torch.no_grad()
def refdata(net,name):
    path=D9/f'{name}-refs.npz'
    if path.exists():return
    sources,allowed=ref_mad(name)
    r=load_reg(name)
    o=r['obs'];oc=r['cover']
    l=torch.empty_like(r['layers']);v=torch.empty_like(r['v'])
    picked=np.zeros((len(o),2),np.int32)
    for cat in sorted({r[0] for r in allowed}):
        ids=[i for i,a in enumerate(allowed) if a[0]==cat]
        bank=sorted(set(j for i in ids for j in allowed[i][1]))
        use=np.array([[j in allowed[i][1] for j in bank] for i in ids])
        layer,val,sup=ref_batch(sources[bank],o[ids],oc[ids],use)
        picked[ids]=np.int32(bank)[sup.cpu().numpy()]
        l[ids]=layer;v[ids]=val
    assert all(i in allowed[k][1] for k,sel in enumerate(picked) for i in sel)
    terms=torch.cat([observable9(net,*args) for args in zip(*(a.split(28) for a in (o,l,v,oc)))])
    assert torch.isfinite(terms).all()
    with path.open('xb') as f:np.savez(f,x=terms.cpu().numpy().astype('f2'),picked=picked,v=v.cpu().numpy())
    print('normal photos',name,len(o),float(v[:,0].mean()),flush=True)
def make_refs(net,s):
    if s=='test':assert (D9/'sealed.json').exists()
    for k in names9(s,'real')+[s+'-partial',s+('-extra' if s=='train' else '-blind')]:
        refdata(net,k)
if __name__=='__main__':
    net,head=load9();cv2.setNumThreads(1)
    for s in ('dev','train'):make_refs(net,s)
