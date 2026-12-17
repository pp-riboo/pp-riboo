"""Visible-image evidence in the coordinate frame of the query. No assembly labels are used."""
from register09 import *
from data09 import targets9
def proximity(obs,ref):
    # The smallest true photometric disagreement within a 5 x 5 window of a proposed 3D surface.
    # No ID, known angle, source, label, target coordinate or mask is provided to the classifier.
    m,rgb=obs[:,:1],obs[:,1:]
    h,t=ref[:,:1],ref[:,1:]
    tiles=F.unfold(torch.cat([m,rgb],1),kernel_size=5,padding=2).view(len(obs),4,25,96,96)
    win=tiles[:,1:];fg=tiles[:,:1]
    err=(win-t[:,:,None]).square().mean(1,keepdim=True)
    err=err+(1-fg)*.36
    return h*err.amin(2)
def observable9(net,o,l,v,c):
    # Inpainting the occluded part with identical expected pixels on both sides prevents a cover
    # from looking like a hole in the feature encoder. Evidence scores still require a visible pixel.
    visible=(1-c)
    ref=l[:,0]
    filled=o.clone()
    filled[:,:1]=visible*o[:,:1]+c*ref[:,:1]
    filled[:,1:]=visible*o[:,1:]+c*ref[:,1:]
    a=encode9(net,filled,l,v)
    h=ref[:,:1];m=o[:,:1]
    missing=h*(1-m)*visible
    grid=grid9(96).abs().amax(2)[None,None].expand(len(m),1,-1,-1)
    def box(z,k):return F.max_pool2d(z,k,1,k//2)
    dc=(o[:,1:]-ref[:,1:]).abs().mean(1,keepdim=True)*h*visible
    minimal=torch.cat([proximity(q,r) for q,r in zip(o.split(12),ref.split(12))])*visible
    extra=torch.cat([c,box(c,5),box(c,13),grid,(grid>.932).float(),h*visible,m*visible,missing,
                 h*(1-box(m,5))*visible,h*(1-box(m,11))*visible,
                 (1-h)*m*visible,dc,dc*m,minimal,minimal*m,
                 h*visible*(1-m)*l[:,1,:1]],1)
    return torch.cat([a,F.avg_pool2d(extra,2)],1)
@torch.no_grad()
def fields(net,name):
    p=D9/(name+'-open.npz')
    if p.exists():return
    data=load_reg(name.removesuffix('-fixed'))
    o,l,v,c=(data[k] for k in ('obs','layers','v','cover'))
    ids=data['ids']
    if name.endswith('-fixed'):
        _,s,i,fixed=name.split('-')
        l,ids=aligned_intact(s,int(i))
        v=torch.ones_like(v)
    x=torch.cat([observable9(net,*args) for args in zip(*(a.split(36) for a in (o,l,v,c)))])
    assert x.shape==(len(o),64,48,48) and torch.isfinite(x).all()
    with p.open('xb') as file:np.savez(file,x=x.cpu().numpy().astype('f2'),ids=ids)
def gen_fields(net,split):
    if split=='test':assert (D9/'sealed.json').exists()
    for arm in ('real','pair','pose','fixed'):
        for i,name in enumerate(names9(split,arm)):
            fields(net,name)
            if i%12==0:print('extracted',name,flush=True)
def visible_data(split,arms=('real','pair','pose','fixed')):
    if split=='test':assert (D9/'sealed.json').exists()
    chunks=[];Y=[];rows=[];ID={}
    for arm in arms:
        for name in names9(split,arm):
            with np.load(D9/f'{name}-open.npz',allow_pickle=False) as f:
                chunks.append(torch.from_numpy(f['x']).cuda())
                if arm in ('pose','fixed'):ID[name]=f['ids']
            r,y=targets9(name,arm)
            rows.extend(r);Y.append(y)
    x=torch.cat(chunks);y=torch.cat(Y)
    m=torch.tensor([r['kind']!='hidden' and r['label']==1 for r in rows],device='cuda')
    assert len(rows)==len(x) and ((y[:,0].amax((1,2))>0)==m).all()
    return dict(x=x,y=y,rows=rows,m=m,owners=ID)
if __name__=='__main__':
    net,head=load9()
    for split in ['dev','train']:gen_fields(net,split)
