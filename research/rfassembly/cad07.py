"""New matched pairs from already reviewed 31040 LDraw scenes. No held product inputs."""
from generate import *
from hashlib import sha256
opts=read(A/'protocol07.json')
J=P/'v07'
J.mkdir(exist_ok=True)
def render():
    assert not (J/'cad.json').exists()
    rng=np.random.default_rng(opts['seed'])
    rows=[];normal=[];fault=[];nids=[];fids=[];refs=[];refids=[];moved=[];mids=[]
    for i in range(opts['synthPairs']):
        key=f'car-step-{2+i%20:02}'
        parts,_,_,source=meshes(key)
        view=[rng.uniform(-180,180),rng.uniform(9,73),rng.uniform(.78,1.),bool(i%2),rng.uniform(-20,20)]
        n,p=raster(key,view)
        count=np.bincount(n[:,:,0].ravel(),minlength=len(parts)+1)
        candidates=np.where(count>=350)[0];candidates=candidates[candidates!=0]
        assert len(candidates)
        short=candidates[count[candidates]<=1800]
        target=int(rng.choice(short if i%2 and len(short) else candidates))
        _,name,design,*_=parts[target-1]
        m,_=raster(key,view,'missing',name)
        assert target not in m[:,:,0] and np.array_equal((m[:,:,0]!=n[:,:,0]),n[:,:,0]==target)
        # Common background, palette and illumination for the pair, distinct reference exposures.
        seed=int(rng.integers(1<<31))
        def frame(a):return paint(a,p,np.random.default_rng(seed),'train')
        normal.append(frame(n));fault.append(frame(m));nids.append(n[:,:,0]);fids.append(m[:,:,0])
        rv=[];ref=[];rid=[]
        for sign in [0,-1,1]:
            pose=[view[0]+sign*rng.uniform(3,10),view[1]+sign*rng.uniform(-5,5),view[2],view[3],view[4]]
            a,_=raster(key,pose)
            rgb=frame(a)
            rgb=np.clip(rgb.astype('f')*rng.uniform(.89,1.11)+rng.uniform(-8,8)+rng.normal(0,2,rgb.shape),0,255).astype('uint8')
            rv.append(pose);ref.append(rgb);rid.append(a[:,:,0])
        refs.append(ref);refids.append(rid)
        kind=''
        if i<opts['perturb']:
            kind=['wrong_position','wrong_orientation'][i%2]
            a,_=raster(key,view,kind,name)
            moved.append(frame(a));mids.append(a[:,:,0])
        rows.append(dict(key=key,asset=source,target=target,design=design,view=view,ref=rv,extra=kind,missing_pixels=int(count[target])))
    np.savez(J/'cad.npz',normal=normal,fault=fault,nids=nids,fids=fids,refs=refs,refids=refids,moved=moved,mids=mids)
    save(J/'cad.json',dict(rows=rows,plan=sha(A/'protocol07.json'),data=sha(J/'cad.npz')))
    print('pairs',len(rows),'small',sum(r['missing_pixels']<=1800 for r in rows),'designs',len(set(r['design'] for r in rows)),flush=True)
def replay():
    f=read(J/'cad.json')
    assert sha(J/'cad.npz')==f['data'] and f['plan']==sha(A/'protocol07.json')
    items=[]
    with np.load(J/'cad.npz') as raw:
        for rgbkey,idkey in [('normal','nids'),('fault','fids'),('moved','mids')]:
            for im,mask in zip(raw[rgbkey],raw[idkey],strict=True):
                nums=np.flatnonzero(np.bincount(mask.ravel())>=64)
                nums=nums[nums!=0]
                assert 0<len(nums)<=100
                boxes=[]
                for k in nums:
                    x,y,w,h=cv2.boundingRect(np.uint8(mask==k))
                    boxes.append([(x+w/2)/SIZE,(y+h/2)/SIZE,w/SIZE,h/SIZE])
                items.append(dict(rgb=im,mask=mask,numbers=nums,boxes=np.float32(boxes),
                       image_digest=sha256(im.tobytes()).hexdigest()))
    return items
if __name__=='__main__':
    render()
    print('new segmentation frames',len(replay()))
