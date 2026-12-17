"""Closed-gallery retrieval in anonymous frames. A single observation produces evidence for every reference."""
from search36 import *
GALLERY36=S36/'index'
CONFIG_SEARCH36=GALLERY36/'method.json'
STRATEGY36=S36/'locked.json'
def design36():
    return dict(model=sha09(RESULT28),v28=sha09(LEARN28/'reload.json'),settings=SEARCH36,
        dev_reference=sha09(INPUT24),reserve=sha09(RESERVE36),names={z:projects36(z)for z in ['dev','new']},
        code=codes24('gallery36 search36 pilot29 optimize29 coarse29 predict30 geometry29 collect36 observe28'),
        scope='Every photo tested against every reference surface, without providing the requested assembly. Existing training photos excluded. Candidate library covers previously studied objects in unseen views. No reference camera. No action triggered by rank.')
def collection_36(z):
    return GALLERY36/z
def pictures36(z):
    if z=='new':assert STRATEGY36.is_file()
    return masked36(z)
def broad36(z):
    seed25(SEED29);torch.set_num_threads(2);cv2.setNumThreads(1)
    assert z in ['dev','new']
    if z=='new':assert STRATEGY36.is_file()
    frozen_file(CONFIG_SEARCH36,design36())
    start=perf_counter()
    folder=collection_36(z);ims=pictures36(z);hash_images=hashlib.sha256(ims.tobytes()).hexdigest()
    file=folder/'fields.npz'
    note=file.with_suffix('.json')
    if not note.is_file():
        m=latest28();obs=many28(m,ims)
        h=save30(file,obs,S36)
        frozen_file(note,dict(recipe=sha09(CONFIG_SEARCH36),origin=hash_images,views=len(ims),digest=h))
        del m,obs
    shot=read09(note)
    assert shot['recipe']==sha09(CONFIG_SEARCH36)and shot['origin']==hash_images
    obs=load30(file,shot['digest'])
    record={}
    print('gallery',z,len(ims),'photos',int(perf_counter()-start),'seconds',flush=True)
    for j,n in enumerate(projects36(z)):
        output=folder/(n+'.npz')
        meta=output.with_suffix('.json')
        if not meta.exists():
            g=mobile_mesh36(n)
            table=rough36(g,ims,obs)
            sig=save30(output,table,S36)
            frozen_file(meta,dict(geometry=n,input=sha09(note),hash=sig))
        entry=read09(meta)
        assert entry['input']==sha09(note)and entry['geometry']==n and entry['hash']==sha09(output)
        record[n]=sha09(meta)
        print('queried',z,j+1,'of',len(projects36(z)),int(perf_counter()-start),'s',flush=True)
    frozen_file(GALLERY36/(z+'.json'),dict(goal=sha09(CONFIG_SEARCH36),input=sha09(note),objects=record))
def proposals36(z):
    record=read09(GALLERY36/(z+'.json'));dir=collection_36(z)
    assert record['goal']==sha09(CONFIG_SEARCH36)and record['input']==sha09(dir/'fields.json')
    candidates=[]
    for n in projects36(z):
        meta=dir/(n+'.json')
        assert record['objects'][n]==sha09(meta)
        candidates.append(load30(meta.with_suffix('.npz'),read09(meta)['hash']))
    return {k:np.stack([row[k]for row in candidates],axis=1)for k in candidates[0]}
def photo_observations36(z):
    path=collection_36(z)/'fields.npz'
    note=read09(path.with_suffix('.json'))
    assert note['recipe']==sha09(CONFIG_SEARCH36)
    return load30(path,note['digest'])
def success36(q,y):
    index=np.argsort(-q,axis=1,kind='stable')
    k=(index==y[:,None]).argmax(1)
    return {str(j):int(np.sum(k<j))for j in [1,2,3,5,8]}
def y36(z):
    assert z=='dev'or FINAL36.exists()
    ids=projects36(z)
    return np.int32([ids.index(n)for n,row in masked36(z,True)])
def prelim36():
    pred=proposals36('dev')
    y=y36('dev')
    print('initial gallery',len(y))
    for name,i in [('bare',-1),('painted',0)]:
        q=pred['score'][:,:,i]
        v=success36(q,y)
        print(name,v,flush=True)
if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='report':prelim36()
        else:broad36(arg)
