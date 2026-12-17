"""Package labelled public archives into anonymous per-shape RGB banks. Keep scoring labels in separate files."""
from cadcheck11 import *
from align09 import scenes
from occlusion09 import varied_real
from variants09 import independent
from grade09 import prediction
from source10 import frozen_file
LAB=Z11/'physical'
def cohorts11():
    return [('train','Bird'),('dev','Unicorn'),('test','Pig'),('test','Elephant')]
def raw_input11(split,name):
    # All photos from the fixed local evaluation definition. No user captures.
    img,rows=scenes(split)
    assert len(img) and len(rows)
    inputs=[];meta=[];masks=[]
    def add(pic,role,label,mask,index):
        assert pic.shape==(384,384,3)
        if mask is None:mask=np.zeros((384,384),'u1')
        meta.append(dict(family=role,label=int(label),origin=int(index)))
        inputs.append(pic);masks.append(np.uint8(mask>0))
    for j,(i,refs,y,cat,mask)in enumerate(rows):
        if name!=cat:continue
        add(img[i],'original',y,mask,j)
        if split!='test'and y!=2:
            for k in range(2):
                v='crop'if k else 'partial'
                crop,reg,area,fraction=independent([img[i]],mask if y else np.zeros((384,384),'u1'),v,
                    PLAN11['seed']+13*j+k)
                if y and reg.sum()<8:continue
                add(crop[0],'random_'+v,y,reg,j)
    if split=='test':
        # Historical paired benchmark uses the actual removed region only for making a partially observed case.
        # Neither the region, the photo type nor the label survives in the forecast packet.
        shots,t=varied_real(split)
        for j,(q,r)in enumerate(zip(shots,t)):
            if r['category']==name:add(q,r['kind'],r['label'],r['gt'],j)
    rng=np.random.default_rng(PLAN11['seed']+sum(map(ord,name)))
    order=rng.permutation(len(inputs))
    return np.stack(inputs)[order],[meta[j]for j in order],np.stack(masks)[order]
def package11(split,name):
    assert (split,name)in cohorts11()
    folder=LAB/'frames';folder.mkdir(parents=True,exist_ok=True)
    a=folder/(name+'-rgb.npz');b=folder/(name+'-score.npz')
    ims,meta,masks=raw_input11(split,name)
    assert len(meta)==len(masks)==len(ims)
    if not a.exists():
        with a.open('xb')as f:np.savez(f,rgb=ims)
    if not b.exists():
        with b.open('xb')as f:np.savez_compressed(f,metadata=json.dumps(meta),masks=np.packbits(masks,axis=2))
    with np.load(a,allow_pickle=False)as f:assert np.array_equal(f['rgb'],ims)
    with np.load(b,allow_pickle=False)as f:assert json.loads(str(f['metadata']))==meta and np.array_equal(f['masks'],np.packbits(masks,axis=2))
    manifest=dict(division=split,category=name,n=len(ims),rgb=sha09(a),labels=sha09(b))
    print(name,len(ims),Counter((r['family'],r['label'])for r in meta),flush=True)
    return manifest,{hashlib.sha256(p.tobytes()).hexdigest()for p in ims}
def prepare11():
    m={};seen=set()
    for split,name in cohorts11():
        row,digests=package11(split,name)
        assert not seen&digests
        seen|=digests;m[name]=row
    frozen_file(LAB/'photos.json',dict(data=m,code=sha09(A/'madpack11.py'),cad=verify11(),unique=len(seen),source='MAD-Real public legacy challenge and paired derivatives only.'))
def packet11(name,labels=False):
    data=read09(LAB/'photos.json')
    assert sha09(A/'madpack11.py')==data['code']
    row=data['data'][name]
    path=LAB/'frames'/(name+('-score'if labels else '-rgb')+'.npz')
    assert sha09(path)==row['labels'if labels else 'rgb']
    if row['division']=='test':
        assert (LAB/('locked.json'if not labels else 'blind-scores.json')).is_file()
    with np.load(path,allow_pickle=False)as a:
        if labels:return json.loads(str(a['metadata'])),np.unpackbits(a['masks'],axis=2)
        assert a.files==['rgb']
        return a['rgb']
if __name__=='__main__':
    cv2.setNumThreads(1)
    prepare11()
