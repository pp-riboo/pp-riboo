"""Queries for interior alignment. Only train/dev physical exposures and OMR geometry. No audit data paths."""
from plan18 import *
from trial16 import *
CAMP18=S18/'school'
def schdef18():
    return dict(protocol=sha09(CHOICE18),create=sha09(A/'school18.py'),baseline=sha09(A/'checks16.json'),
         library=sha09(REF15/'basis.json'),data={s:[sha09(p/(s+'.json'))for p in [REF15,D16,BANK16]]for s in ('train','dev')},
         limit='Camera rotations from the teaching side only. No nominal ID or camera information in the forecast inputs. Shape, tone, pose, cropped foreground and lighting varied. Omitted render pairs are not independent evidence of physical removal.')
def source18(split,i):
    assert split in ['dev','train']and 0<=i<len(entities15(split))
    return CAMP18/split/f'{i:03}.npz'
def unpack18(p):
    with np.load(p,allow_pickle=False)as z:return dict(z)
def scan18(split,i):
    a=scene16(split,i);name=entities15(split)[i][1]
    chosen=np.flatnonzero(np.isin(a['tags'],['photo','rods','blocks','lobes']))
    keys=frame_names(name)+selection16()[split][name]
    assert 3*len(keys)==len(chosen)and np.array_equal(a['source'][chosen],chosen)
    cameras=[calibration16(split,name,x)if x in selection16()[split][name]else pose_for_grading(name,x)for x in keys]
    rot=np.stack([e[:3,:3]*FLIP15 for e,k in cameras])
    return dict(rgb=a['images'][chosen],truth=a['masks'][chosen,1],tags=a['tags'][chosen],
           orientation=np.repeat(rot,3,axis=0),color=np.zeros(len(chosen),bool),modified=np.zeros(len(chosen),bool))
def omr18(split,i,loose):
    pics=bank15(split,i)['renders']
    rng=np.random.default_rng(SEED18+137*i+(0 if split=='train'else 200000))
    source=np.random.default_rng(PLAN15['seed']+32*i+(0 if split=='train'else 100000))
    _,item=entities15(split)[i]
    count=len(groups12()[split][item]['part'])
    images=[];orient=[];truth=[];labels=[];known=[];edited=[]
    for j,img in enumerate(pics):
        az=source.uniform(-180,180)
        tilt=source.uniform(6,76)if j%4 else source.uniform(-70,5)
        roll=source.uniform(-38,38)
        gap=int(source.integers(1,count+1))if j%3==2 else None
        distance=source.uniform(1.92,4.65)
        if j==0 and item%40==0:
            m=mesh15(split,i)
            assert count+1==len(m[2])
            expected=view15(m,(az,tilt,roll),248,distance,gap,True)
            assert np.array_equal(expected,img)
        orient.append(matrix15(np.float64([az,tilt,roll])))
        # Simulate exposure changes but keep assembly appearance and the guide's nominal colors distinct.
        base=plate15(rng,j%7==2)
        if rng.random()<.64:
            for v in range(int(rng.integers(3,11))):
                a,b=rng.uniform(-30,405,2).astype(int)
                c=tuple(float(z)for z in rng.uniform(11,248,3))
                cv2.circle(base,(a,b),int(rng.integers(7,63)),c,-1)
        size=int(rng.uniform(188,382));center=np.int32(192+rng.uniform(-1,1,2)*(186-.42*size))
        left,top=(center-size//2).clip(0,384-size)
        colorized=(np.float32(img)*rng.uniform(.78,1.3,3)*rng.uniform(.72,1.18)).clip(0,255)
        m=np.float32(img[:,:,0]>0)
        mask=cv2.resize(m,(size,size))
        col=cv2.resize(colorized,(size,size))
        ty=np.s_[top:top+size,left:left+size]
        base[ty]=col+base[ty]*(1-mask[:,:,None])
        matte=np.zeros((384,384),bool);matte[ty]=mask>.5
        assert matte.any()
        truth.append(reduced16(matte))
        im=np.uint8((base+rng.normal(0.,rng.uniform(.1,5.),base.shape)).clip(0,255))
        if rng.uniform()<.72:im=cv2.GaussianBlur(im,(5,5),rng.uniform(.5,1.65))
        extra='plain'
        if j in (2,3,6,8):
            extra=['rods','blocks','lobes'][(i+j)%3]
            im,cov=wrap16(rng,im,matte,extra,loose)
        labels.append('cad-'+extra)
        known.append(bool((i+j)%3));edited.append(gap is not None);images.append(im)
    return dict(rgb=np.stack(images),truth=np.stack(truth),orientation=np.stack(orient),
                       tags=np.array(labels),color=np.asarray(known),modified=np.asarray(edited))
def school18(split):
    assert split in ('train','dev')and not LOCK18.exists()
    frozen_file(CAMP18/'setup.json',schdef18())
    loose=read_single16(split);summary=Counter();ledger=[]
    since=perf_counter()
    for i,(family,n)in enumerate(entities15(split)):
        path=source18(split,i)
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            v=scan18(split,i)if family=='scan'else omr18(split,i,loose)
            assert np.isfinite(v['orientation']).all()
            np.testing.assert_allclose(np.linalg.det(v['orientation']),1.,atol=.001)
            assert len(set(len(q)for q in v.values()))==1
            with path.open('xb')as f:np.savez(f,**v)
        else:v=unpack18(path)
        summary.update(v['tags'].tolist());summary['modified']+=int(v['modified'].sum());summary['color']+=int(v['color'].sum())
        ledger.append(sha09(path))
        if not i or (i+1)%50==0:print('prepare',split,i+1,round(perf_counter()-since,1),flush=True)
    frozen_file(CAMP18/(split+'.json'),dict(source=sha09(CAMP18/'setup.json'),groups=ledger,counts=dict(summary)))
    print(split,summary,flush=True)
def learn18(split,i):
    conf=read09(CAMP18/(split+'.json'))
    path=source18(split,i)
    assert conf['source']==sha09(CAMP18/'setup.json')and conf['groups'][i]==sha09(path)
    return unpack18(path)
if __name__=='__main__':
    cv2.setNumThreads(1);torch.set_num_threads(2)
    for split in sys.argv[1:]:school18(split)
