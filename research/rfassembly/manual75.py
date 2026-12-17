"""No same-object real reference. Compare against normal 3D renders instead. Do not infer physical IDs from MAD."""
from referencefit74 import *
from sources09 import normal_views,source_dirs,arc
import zipfile
Q=P/'v75'
O=Q/'pairs'
EXTRA=['Gorilla','Cat']
def specification75():
    bank={name:filehash(P/'v09'/(name+'-intact.npz'))for name in [*inputs74(),*EXTRA]}
    return dict(program=src('manual75','match74','reference74','referencefit74'),bank=bank,parent=filehash(OUTPUT/'choice.json'),
        sources=filehash(M/'features.json'),
        rule='Replace all real reference photographs by 48 uniformly spaced public MAD-Sim training/good views of the same object. Align from RGB only. No test mask, product-specific real tuning or camera. Score real regressions separately from full Gorilla and Cat missing + good test simulations. Product-level holdout with respect to current training. A previous experiment may have seen these test categories.',
        cutoff='Frozen 74. Compare with separate domain adaptation train using Bird, Parrot and Scorpion only, Unicorn dev only. Only unlabeled inputs to the procedure. Neither experiment selectable by test.',
        automatic=False)
def ref75(n):
    rgb,_,_,_=normal_views(n);assert len(rgb)==210
    indices=np.linspace(0,len(rgb)-1,48).round().astype('i')
    return np.stack([cv2.resize(rgb[i],(384,384),interpolation=cv2.INTER_CUBIC)for i in indices])
def synthetic75(n):
    assert n in EXTRA
    base=source_dirs()[n]
    with zipfile.ZipFile(arc)as z:
        raw=[q for q in z.namelist()if any(q.startswith(base+'test/'+t+'/')for t in ('good','Missing'))and q.endswith('.png')]
        # No class, filename or correspondence is fed to the model. Use a content-defined order.
        pairs=[]
        for key in raw:
            b=z.read(key);x=cv2.imdecode(np.frombuffer(b,'u1'),1);assert x.shape==(800,800,3)
            pairs.append((sha(b),key,cv2.resize(x,(384,384),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()))
    pairs.sort(key=lambda row:row[0])
    assert len(set(a[0]for a in pairs))==len(raw)
    return np.stack([a[2]for a in pairs]),[a[1]for a in pairs]
def synthetic_target(n):
    assert (Q/'sealed.json').exists()
    pixels,keys=synthetic75(n);m=np.zeros((len(keys),384,384),'u1')
    y=[]
    with zipfile.ZipFile(arc)as z:
        for j,key in enumerate(keys):
            label=int('/Missing/' in key);y.append(label)
            if label:
                gt=key.replace('/test/','/ground_truth/').removesuffix('.png')+'_mask.png'
                im=cv2.imdecode(np.frombuffer(z.read(gt),'u1'),0);assert im.shape==(800,800)
                m[j]=cv2.resize(im,(384,384),interpolation=cv2.INTER_AREA)>0
    return np.int32(y),m.astype(bool)
def codes75(model,ims):
    chunks=[encode74(model,ims[j:j+8])for j in range(0,len(ims),8)]
    return {k:np.concatenate([x[k]for x in chunks])for k in chunks[0]}
def construct75(ref,query):
    n=len(ref['deep'])
    def field(k):return torch.as_tensor(np.concatenate([ref[k],query[k]]),device='cuda')
    z=field('deep');v=field('local').float()
    labs=[pairs(z,v,i,n)for i in range(n,len(z))]
    x,order,reliability=[np.stack(a)for a in zip(*labs)]
    assert np.isfinite(x).all()
    return dict(pair=x,order=order,score=reliability,transform=query['affine'])
def generate():
    initialize37();save(Q/'plan.json',specification75())
    m=latest28();tick=time.perf_counter();files={}
    for name in [*inputs74(),*EXTRA]:
        f=O/(name+'.npz')
        if not f.exists():
            ref=codes75(m,ref75(name))
            if name in EXTRA:
                ims,_=synthetic75(name)
                query=codes75(m,ims)
            else:
                path=M/'codes'/(name+'.npz')
                assert filehash(path)==rd(M/'features.json')['files'][name]
                n=len(inputs74()[name]['bank'])
                with np.load(path)as a:query={k:a[k][n:]for k in a.files}
            result=construct75(ref,query)
            archive(f,**result)
            del query,result
        files[name]=filehash(f)
        print(name,round(time.perf_counter()-tick),'s',flush=True)
    save(Q/'ready.json',dict(config=filehash(Q/'plan.json'),files=files))
def evidence75(n):
    f=O/(n+'.npz')
    assert filehash(f)==rd(Q/'ready.json')['files'][n]
    with np.load(f)as d:return d['pair'],d['transform']
def restore74():
    choice=rd(OUTPUT/'choice.json')
    assert filehash(OUTPUT/'norm.safetensors')==choice['normalization']
    net=[]
    for item in choice['winner']['inputs']:
        f=OUTPUT/item['file'];assert filehash(f)==item['hash']
        m=Comparator().cuda();m.load_state_dict(load_file(str(f)))
        net.append(m.eval())
    return net,load_file(str(OUTPUT/'norm.safetensors'),device='cuda'),choice['winner']['cut']
@torch.no_grad()
def ensemble75(net,norm,x,move):
    order=[]
    for j in range(0,len(x),16):
        t=norm74(groups74(torch.as_tensor(x[j:j+16],device='cuda').float()),norm)
        order.append(torch.stack([m(t)for m in net]).mean(0))
    y=torch.cat(order)
    return outputs(y,move)
if __name__=='__main__':generate()
