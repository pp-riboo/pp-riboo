"""Keep calibration, intact projection, query evidence and ground truth separate."""
from rf09 import load9,begin9,normalize,infer9,cuda
from pose09 import *
from features05 import cases
from features08 import add_photos
def scenes(key):
    if key in ['train','dev','test']:
        if key=='test':assert (D9/'sealed.json').exists()
        return cases(key)
    if key in ['trainplus','devplus']:return add_photos(key.removesuffix('plus'))
    raise ValueError(key)
@torch.no_grad()
def observe(net,head,images):
    batch=[]
    for i in range(0,len(images),8):
        rgb=images[i:i+8]
        a,_=infer9(net,head,normalize(rgb))
        x=cuda(np.stack(rgb)).permute(0,3,1,2)/255
        batch.append(torch.cat([F.avg_pool2d(a,2),F.avg_pool2d(x,4)],1))
    return torch.cat(batch)
@torch.no_grad()
def align(net,head,key,images,rows):
    # Only a query's category and RGB feed the fitter. Precomputing independent intact poses is safe.
    observed=observe(net,head,images)
    cache={}
    for cat in sorted(set(r[3] for r in rows)):
        keys=sorted({r for i,refs,y,c,m in rows if c==cat for r in [i,*refs]})
        template=Views(cat)
        vals=[]
        for k in range(0,len(keys),16):
            use=keys[k:k+16]
            layers,p,v,b=template.fit(observed[use])
            for idx,ix in enumerate(use):
                assert ix not in cache
                cache[ix]=(layers[idx],p[idx],v[idx],b[idx])
            vals.extend(v[:,0].cpu().tolist())
        print(key,cat,len(vals),np.round(np.quantile(vals,[.1,.5,.9]),3).tolist(),flush=True)
        del template
    assert len(cache)==len(images)
    fields={name:torch.stack(a).cpu().numpy() for name,a in zip(('layers','p','v','coarse'),zip(*(cache[i] for i in range(len(images)))))}
    fields['obs']=observed.cpu().numpy()
    for name in ['layers','obs']:fields[name]=fields[name].astype('f2')
    assert all(np.isfinite(x).all() for x in fields.values())
    path=D9/f'{key}-pose.npz'
    with path.open('xb') as f:np.savez(f,**fields)
def read_pose(key):
    with np.load(D9/f'{key}-pose.npz',allow_pickle=False) as f:return {k:gpu9(f[k]) for k in f.files}
@torch.no_grad()
def summary(key,rows):
    q=read_pose(key)
    lines=[]
    for c in sorted({r[3] for r in rows}):
        for kind in (0,1,2):
            sel=[r for r in rows if r[3]==c and r[2]==kind]
            if not sel:continue
            ix=[r[0] for r in sel]
            obs=q['obs'][ix];lay=q['layers'][ix,0]
            m=obs[:,0];pred=lay[:,0]
            err=(pred*(1-F.max_pool2d(m[:,None],3,1,1)[:,0])).sum((1,2))/pred.sum((1,2)).clamp_min(1)
            p=F.avg_pool2d
            diff=p((pred*(1-m))[:,None],3)[:,0]
            peak=diff.flatten(1).argmax(1).cpu().numpy()
            loc=[]
            if kind==1:
                for k,r in enumerate(sel):
                    gt=r[4];y,x=divmod(int(peak[k]),32)
                    loc.append(gt[24*(y//2):24*(y//2+1),24*(x//2):24*(x//2+1)].max()>0)
            print(c,kind,'fit',float(q['v'][ix,0].median().item()),'gap',round(float(err.median()),3),'localized',sum(loc),len(ix),flush=True)
            if kind==2:continue
            tiles=[]
            for k,r in enumerate(sel[::max(1,len(sel)//4)][:4]):
                j=r[0];p0=q['obs'][j];p1=q['layers'][j,0]
                ov=(p0[1:]*.4+torch.stack([p1[0]*(1-p0[0]),p0[0]*p1[0],(1-p1[0])*p0[0]])*.6)
                combo=torch.cat([p0[1:],p1[1:]+(1-p1[:1])*.25,ov],2)
                tile=np.uint8(combo.permute(1,2,0).cpu().numpy().clip(0,1)*255).copy()
                if r[4] is not None:
                    contour=cv2.findContours(np.uint8(cv2.resize(r[4],(96,96),interpolation=3)>0),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
                    cv2.drawContours(tile,contour,-1,(250,230,10),1)
                tiles.append(tile)
            lines.append(np.hstack(tiles))
    path=D9/(key+'-alignment.jpg')
    if not path.exists():cv2.imwrite(str(path),np.vstack(lines)[:,:,::-1])
def go(splits):
    net,head=load9()
    for key in splits:
        ims,rows=scenes(key)
        if not (D9/f'{key}-pose.npz').exists():align(net,head,key,ims,rows)
        summary(key,rows)
if __name__=='__main__':go(['dev','train','devplus','trainplus'])
