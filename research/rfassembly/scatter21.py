"""Build scattered scenes from the train-only LDraw image bank. Occluded labels contain visible pixels only."""
from turntable20 import *
from collections import Counter
import math
S21=P/'v21'
PAPER21=S21/'scenes'
SET21=S21/'setup.json'
SEAL21=S21/'decision.json'
SEED21=210051
SCHEMA21=dict(goal='Find and segment loose objects before retrieving a catalogue number. No gold boxes for the scene path. Additional task, not an installation or error oracle.',
     count={'train':1792,'dev':160},extent=384,seed=SEED21,min_pixels=42,
     training='All images are counterfactual composites of the supervised part crops. Use no test pixels, test backgrounds or category priors. For detector re-training additionally replay only prior v04 training masks to limit regression.',
     role='Use supplementary dev categories for generated scenes and original development splits only. No test calibration. Position-only and joint position plus ID metrics. Failure of secondary technology must not change the step guide.',
     generation='Ten to thirty-six pieces on randomly lit surfaces with deliberate overlap, repeated colors and shadows. Separate dense and isolated cells. Synthetic process provides visible area. Does not simulate locking or certify part visibility in assemblies.')
def setup21():
    return dict(config=SCHEMA21,inventory=sha09(SOURCES20),code=sha09(A/'scatter21.py'),
        data={k:sha09(TURN20/(k+'.json'))for k in ['query','extension']})
def sceneplan21():
    assert read09(SET21)==setup21()
    return SCHEMA21
def material21(rng,sz):
    tone=np.float32(rng.choice([[224,212,195],[190,156,119],[200,177,150],[79,88,89],[208,212,212],[241,241,239],[35,35,40],[134,159,160],[151,164,187]]))
    tone=np.clip(tone+rng.normal(0,12,3),12,250).astype('f')
    light=cv2.resize(rng.normal(0,16,(3,3)).astype('f'),(sz,sz),interpolation=cv2.INTER_CUBIC)
    if rng.random()<.50:
        grain=cv2.resize(rng.normal(0,6,(240,6)).astype('f'),(sz,sz))
        if rng.random()<.4:grain=grain.T
        light+=grain
    img=tone+light[:,:,None]
    if rng.random()<.24:
        step=int(rng.integers(14,72))
        shade=(tone*rng.uniform(.38,.9)).tolist()
        for i in range(int(rng.integers(step)),sz,step):
            cv2.line(img,(i,0),(i,sz),shade,1)
            cv2.line(img,(0,i),(sz,i),shade,1)
    if rng.random()<.28:
        for _ in range(int(rng.integers(1,5))):
            x,y=rng.integers(20,sz-20,2);side=int(rng.integers(14,45))
            c=rng.uniform(28.,242.,3)
            cv2.rectangle(img,(x,y),(x+side,y+side),tuple(c),-1)
            if rng.random()<.65:cv2.rectangle(img,(x+3,y+3),(x+side-3,y+side-3),(228.,228.,228.),2)
    return img
COLOR21=np.float32([[158,28,30],[33,42,53],[31,33,37],[210,215,211],[250,244,235],[98,102,108],[151,162,167],[95,96,97],
    [50,122,181],[243,197,72],[211,120,69],[41,123,95],[109,151,146],[36,37,38],[128,55,39]])
def compose21(rng,bank,index):
    size=384
    ncol=int(rng.integers(3,7));nrow=int(rng.integers(max(3,ncol-1),min(7,ncol+2)))
    n=int(rng.integers(max(8,int(ncol*nrow*.68)),ncol*nrow+1))
    back=material21(rng,size);ids=np.zeros((size,size),'u1')
    one_color=rng.random()<.28
    base=COLOR21[rng.integers(len(COLOR21))]
    label=[];cover=[];offset=rng.uniform(.045,.16)
    cols,rows=size/ncol,size/nrow
    dense=(index%4==0)
    for i,num in enumerate(rng.permutation(ncol*nrow)[:n],1):
        dx,dy=rng.normal(0,offset,2)
        x=int((num%ncol+.50+dx)*cols);y=int((num//ncol+.50+dy)*rows)
        group=int(rng.integers(len(bank)))
        batch,mask=bank[group];j=int(rng.integers(len(batch)))
        a,b,w,h=cv2.boundingRect(mask[j])
        assert w>0 and h>0
        mono=batch[j,b:b+h,a:a+w];fog=mask[j,b:b+h,a:a+w]
        r=(min(cols,rows)/max(w,h))*rng.uniform(*((.76,1.31)if dense else(.32,.96)))
        width=max(2,int(round(w*r)));height=max(2,int(round(h*r)))
        g=cv2.resize(mono,(width,height),interpolation=cv2.INTER_AREA).astype('f')
        m=cv2.resize(fog.astype('f'),(width,height),interpolation=cv2.INTER_AREA)
        if not (m>.5).any():continue
        fill=base if one_color else COLOR21[rng.integers(len(COLOR21))]
        scale=float(g[m>.5].mean())
        ink=(fill+rng.normal(0,5,3)).clip(14,249)
        v=ink[None,None,:]+(g-scale)[:,:,None]*rng.uniform(.55,1.28)
        x0=max(0,min(size-width,x-width//2));y0=max(0,min(size-height,y-height//2))
        dst=(slice(y0,y0+height),slice(x0,x0+width))
        # Cast shadow stays in the RGB channel only.
        pad=6
        shadow=cv2.GaussianBlur(cv2.copyMakeBorder(m,pad,pad,pad,pad,cv2.BORDER_CONSTANT),(0,0),rng.uniform(1.,3.5))
        shiftx=x0-pad+int(rng.integers(-4,6));shifty=y0-pad+int(rng.integers(1,7))
        i0=max(0,shiftx);j0=max(0,shifty);i1=min(size,shiftx+shadow.shape[1]);j1=min(size,shifty+shadow.shape[0])
        patch=shadow[j0-shifty:j1-shifty,i0-shiftx:i1-shiftx]
        back[j0:j1,i0:i1]*=(1.-rng.uniform(.1,.46)*patch[:,:,None])
        back[dst]=v*m[:,:,None]+back[dst]*(1-m[:,:,None])
        ids[dst][m>.5]=i
        label.append((i,group,j,int((m>.5).sum())))
    assert label
    x=back+rng.normal(0,1,(size,size,1)).astype('f')*rng.uniform(.45,4.3)
    if rng.random()<.58:x=cv2.GaussianBlur(x,(5,5),rng.uniform(.24,.95))
    z=x.clip(0,255).astype('u1')
    if rng.random()<.48:
        tmp=cv2.imencode('.jpg',z,[cv2.IMWRITE_JPEG_QUALITY,int(rng.integers(58,94))])[1]
        z=cv2.imdecode(tmp,1)
    areas=np.bincount(ids.ravel(),minlength=40)
    out=np.zeros((36,5),np.int32)
    for j,(i,g,k,n)in enumerate(label):
        out[j]=[i,g,k,n,areas[i]]
    assert sum(out[:,4])==np.count_nonzero(ids) and (out[:,4]<=out[:,3]).all()
    assert out[:,4].max()>=SCHEMA21['min_pixels']
    return z,ids,out
def packs21(role):
    return [PAPER21/role/(f'{j:03}'+'.npz')for j in range(0,SCHEMA21['count'][role],32)]
def stage21(role):
    assert not SEAL21.exists()
    frozen_file(SET21,setup21());mode='query'if role=='train'else'extension'
    keys=keys20(mode)
    bank=[]
    for k in keys:
        a,b,_=getturn20(mode,k);bank.append((a,b.astype('u1')))
    print('loaded',role,len(keys),flush=True)
    track=[];counts=Counter();tic=time.perf_counter()
    for j,dest in enumerate(packs21(role)):
        mark=dest.with_suffix('.json')
        if not mark.exists():
            dest.parent.mkdir(exist_ok=True,parents=True)
            rows=[]
            for h in range(j*32,(j+1)*32):
                rng=np.random.default_rng(SEED21+97*h+43241*(role=='dev'))
                rows.append(compose21(rng,bank,h))
            a,b,c=map(np.stack,zip(*rows))
            if not dest.exists():
                with dest.open('xb')as f:np.savez(f,rgb=a,ids=b,labels=c)
            else:
                with np.load(dest,allow_pickle=False)as z:assert np.array_equal(z['rgb'],a)and np.array_equal(z['ids'],b)
            frozen_file(mark,dict(program=sha09(SET21),digest=sha09(dest),all=int((c[:,:,0]>0).sum()),
                overlapped=int((c[:,:,3]>c[:,:,4]).sum()),used=int((c[:,:,4]>=SCHEMA21['min_pixels']).sum())))
        t=read09(mark)
        assert t['program']==sha09(SET21)and t['digest']==sha09(dest)
        counts.update({k:t[k]for k in ('all','overlapped','used')})
        track.append(t['digest'])
        if j%12==0:print('packed',role,j+1,round(time.perf_counter()-tic,1),flush=True)
    frozen_file(PAPER21/(role+'.json'),dict(program=sha09(SET21),hashes=track,counts=dict(counts)))
    print('done',role,dict(counts),flush=True)
if __name__=='__main__':
    cv2.setNumThreads(1)
    for s in sys.argv[1:]:stage21(s)
