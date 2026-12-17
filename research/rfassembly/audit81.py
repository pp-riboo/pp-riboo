"""Oxford audit RGB is intentionally kept apart from proxy annotations. Verify exact frame hashes before evaluation."""
from focus81 import *
from fresh24 import OUT24
def held():
    data=[];used=set()
    earlier=set(rd(P/'v24/atlas/train.json')['hashes'])|set(rd(P/'v24/atlas/dev.json')['hashes'])
    for group,r in full24('audit').items():
        for x in r['views']:
            if not x['labels']:continue
            p=OUT24/group/'image'/(x['key']+'.png')
            assert p.resolve()==p and p.is_relative_to(OUT24)
            rgb=cv2.imdecode(np.frombuffer(p.read_bytes(),'u1'),cv2.IMREAD_COLOR)[:,:,::-1].copy()
            digest=sha(rgb.tobytes())
            assert digest==x['frame']and digest not in used and digest not in earlier
            used.add(digest)
            fg=read24('audit',group,x,'fg')
            assert rgb.shape[:2]==fg.shape
            sat=cv2.integral(cv2.dilate(np.uint8(fg>0),np.ones((7,7),'u1')))
            data.append((rgb,x['labels'],sat))
    return data
def main():
    z='hold';seed25(810611)
    lock=rd(B/'lock.json');assert lock['plan']==filehash(B/'plan.json')
    assert rd(B/'plan.json')['code']==src('focus81','vision81')
    epoch=rd(OUT/'choice.json')['choice']
    local=real(z);pub=held()
    print('verified disjoint',len(local),'31146',len(pub),'MobileBrick',flush=True)
    v=latest28();rows={}
    for name,ep in [('old',0),('new',epoch)]:
        update(v.net,ep)
        rows[name]=d=dict(local=score(v,[proxy(s)for s in local]),public=score(v,pub),masks=masks(v.net,local))
        for k in ['local','public']:
            print(name,k,[(a,q['values']['hit'],q['values']['tiny'],q['values']['off'])for a,q in d[k].items()],flush=True)
    freeze(B/'hold.json',dict(reference=filehash(B/'lock.json'),rows=rows,choice=lock['choice'],reader=src('audit81')))
if __name__=='__main__':main()
