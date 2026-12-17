"""Point supervision from manual geometry, independent OMR stages and public camera training masks."""
from source67 import *
from atlas24 import read24,full24
from render25 import readcad25,cad25
from find54 import norm26
from books37 import layout37
from functools import lru_cache
D=P/'v68'
B=D/'pixels'
codes=rd(P/'v26/classes.json')['common']
ix={k:i+2 for i,k in enumerate(codes)}
assert len(ix)==286
@lru_cache(1)
def stock68():
    return [ix[k] for k in rd(P/'v54/inventory.json')['all']]
def pair(rgb,ids,labels):
    assert ids.shape==rgb.shape[:2]and ids.max()<512
    lookup=np.ones(512,dtype='u2');lookup[0]=0
    for j,code in labels.items():
        if code is not None:lookup[j]=ix.get(norm26(code),1)
    w,h=rgb.shape[1],rgb.shape[0];u=round(384*w/max(w,h));v=round(384*h/max(w,h))
    if (h,w)!=(384,384):
        full=np.zeros((384,384,3),'u1');owner=np.zeros((384,384),'u2')
        y=(384-v)//2;x=(384-u)//2
        full[y:y+v,x:x+u]=cv2.resize(rgb,(u,v),interpolation=cv2.INTER_AREA)
        owner[y:y+v,x:x+u]=cv2.resize(ids,(u,v),interpolation=cv2.INTER_NEAREST_EXACT)
        rgb,ids=full,owner
    return rgb,np.uint16(ids),lookup
def samples68(z,kind):
    if z not in ('train','dev'):raise ValueError('locked partition')
    if kind=='manual':
        for key in rd(S/'views.json')['keys']:
            f=S/'views'/z/(key+'.npz')
            rows=layout37(key)['rows']
            labels={j:q['design'] for j,q in enumerate(rows,1)if q['source']=='ldraw'}
            with np.load(f)as v:
                for rgb,ids in zip(v['rgb'],v['ids'],strict=True):
                    yield pair(rgb,ids,labels)
    elif kind=='camera':
        for name,data in full24(z).items():
            for q in data['views']:
                yield pair(read24(z,name,q,'rgb'),read24(z,name,q,'id'),{item['i']:item['shape'] for item in q['labels']})
    elif kind=='cad':
        for model,rec,i,j in cad25(z):
            rgb,ids=readcad25(z,rec,i,j)
            yield pair(rgb,ids,{j:x['design']for j,x in enumerate(model['part'],1)})
    else:raise ValueError('unknown group')
def create():
    cv2.setNumThreads(1)
    plan=dict(class_ids=codes,original_inventory=stock68(),sources=[filehash(p)for p in [S/'views/index.json',P/'v25/products.json',P/'v24/inputs.json']],
       script=src('pixels68','source67','atlas24','render25'),description='0 background, 1 unknown/ignored. 286 shared shape outputs. Per visible instance supervision. No prior test RGB or product-step targets.')
    save(B/'basis.json',plan);t=time.perf_counter()
    for z in ['dev','train']:
        for group in ['manual','camera','cad']:
            header=B/z/(group+'.json')
            if header.exists():
                assert rd(header)['plan']==filehash(B/'basis.json');continue
            data=[];count=0;hist=Counter();frames=[];point_ids=[]
            def flush():
                nonlocal data
                path=B/z/group/f'{len(frames):04}.npz'
                buf=io.BytesIO();np.savez(buf,**dict(zip(['rgb','ids','lookup'],[np.stack(x)for x in zip(*data,strict=True)])))
                write(path,buf.getvalue())
                frames.append(dict(file=path.name,n=len(data),sha=filehash(path)));data=[]
            for rgb,ids,lut in samples68(z,group):
                a=np.bincount(ids.ravel(),minlength=len(lut))
                supported=(a>=24)&(lut>=2)
                assert ids.shape==(384,384) and lut[0]==0
                for c in lut[supported]:hist[int(c)]+=1
                data.append((rgb,ids,lut))
                point_ids.append(np.flatnonzero(supported).tolist())
                count+=1
                if len(data)==32:flush()
            if data:flush()
            info=dict(plan=filehash(B/'basis.json'),shards=frames,n=count,hist=hist,points=point_ids,valid=sum(hist.values()))
            save(header,info)
            print(z,group,count,'photos',sum(hist.values()),'visible instances',len(hist),'shapes',round(time.perf_counter()-t),'s',flush=True)
def load68(z,g):
    info=rd(B/z/(g+'.json'));assert info['plan']==filehash(B/'basis.json')
    rows=[]
    for meta in info['shards']:
        p=B/z/g/meta['file']
        assert filehash(p)==meta['sha']
        with np.load(p,allow_pickle=False) as v:
            rows.extend(zip(v['rgb'],v['ids'],v['lookup'],strict=True))
    assert len(rows)==info['n']
    return rows
if __name__=='__main__':create()
