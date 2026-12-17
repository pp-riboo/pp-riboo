"""Reference-only RGB, CPU/GPU inference. Keep public query set separate from intact reference images."""
from source67 import *
from target67 import torch,nn,F,blocks28,standard28,latest28,seed25,raw28,safebytes,load_file
from observe28 import pred28,image28,search28,plane28,grid28,out28
from query37 import initialize37
M=P/'v74'
PUBLIC=P/'v05'
ROLES={'train':['Bird','Parrot','Scorpion'],'dev':['Unicorn'],'test':['Pig','Elephant']}
def inputs74():
    records=rd(PUBLIC/'mad.json')['records']
    splits={}
    for role,names in ROLES.items():
        for name in names:
            rows=[(q['index'],q['refs']) for q in records if q['category']==name and q['split']==role]
            bank=sorted({j for _,v in rows for j in v})
            queries=sorted(i for i,_ in rows if i not in bank)
            assert set(bank).isdisjoint(queries)
            assert all(set(v)==set(bank)-{i}for i,v in rows)
            assert len(queries)+len(bank)==len(set(bank+queries))
            splits[name]=dict(role=role,bank=bank,queries=queries)
    samples=[i for v in splits.values()for i in v['bank']+v['queries']]
    assert len(samples)==len(set(samples))==440
    return splits
def image74(j):
    assert isinstance(j,int)and 0<=j<440
    im=cv2.imread(str(PUBLIC/'frames'/f'{j}.png'),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    assert im.shape==(384,384,3)
    return im[:,:,::-1].copy()
def config74():
    return dict(data=filehash(PUBLIC/'mad.json'),groups=inputs74(),code=src('reference74','observe28','dense28'),
        design='MAD-Real, already held locally. Only distinct official intact training photographs for the same assembly may enter the reference bank. Exclude every bank reference as query (including 122 former train negatives). Freeze RF-DETR-Seg Small with internal DINOv2. Public RGB only. Masks for grading and fitting a separate comparator later. No personal images.',
        automatic=False)
@torch.inference_mode()
def encode74(m,pics):
    im=image28(pics)
    original=pred28(m,im,True)
    b,ok=search28(original)
    shift=b.clone();shift[:,2]=(b[:,2]*1.5).clip(.24,.998)
    shift[~ok]=shift.new_tensor([0.,0.,1.])
    # Leave a margin to see the station on which a removed part might have been.
    sub=grid28(im,plane28(384)[None]*shift[:,None,None,2:]+shift[:,None,None,:2])
    small=F.avg_pool2d(sub,6)
    geo=F.avg_pool2d(pred28(m,sub,True),3)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z=blocks28(m.net,standard28(sub))
    z=F.normalize(z.float(),dim=1,eps=1.e-5)
    pack=torch.cat([small,geo],1)
    return dict(deep=z.half().cpu().numpy(),local=pack.half().cpu().numpy(),affine=shift.cpu().numpy())
def encode():
    initialize37();save(M/'policy.json',config74())
    e=latest28();tic=time.perf_counter()
    hashes=set();files={}
    for name,plan in inputs74().items():
        all_ids=plan['bank']+plan['queries'];pieces=[]
        target=M/'codes'/(name+'.npz')
        for j in range(0,len(all_ids),8):
            pics=np.stack([image74(idx) for idx in all_ids[j:j+8]])
            for im in pics:
                key=sha(im.tobytes());assert key not in hashes
                hashes.add(key)
            if not target.exists():pieces.append(encode74(e,pics))
        if not target.exists():
            data={k:np.concatenate([u[k]for u in pieces],0)for k in pieces[0]}
            assert all(np.isfinite(v).all()for v in data.values())
            archive(target,**data)
        files[name]=filehash(target)
        print(name,'refs',len(plan['bank']),'fresh queries',len(plan['queries']),round(time.perf_counter()-tic,1),flush=True)
    save(M/'features.json',dict(policy=filehash(M/'policy.json'),files=files,unique=len(hashes)))
if __name__=='__main__':encode()
