from frames04 import *
from build03 import D as PREV
RUN=V
DATA=V/'data'
def manual(split):
    for row in read(V/'manual.json'):
        if row['split']!=split:continue
        base=V/'manual'/split/row['name']
        for ext,key in [('.jpg','image'),('.png','mask')]:assert sha(base.with_suffix(ext))==row[key]
        im=cv2.imread(str(base)+'.jpg')[:,:,::-1].copy()
        ids=cv2.imread(str(base)+'.png',0)
        yield im,ids,row

def make(split):
    folder=DATA/split;folder.mkdir(exist_ok=True,parents=True)
    records=[]
    def add(rgb,mask,kind,**kw):
        key=f'{len(records):04}'
        assert np.bincount(mask.ravel())[1:].max()>=64
        assert cv2.imwrite(str(folder/(key+'.jpg')),rgb[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,96])
        assert cv2.imwrite(str(folder/(key+'.png')),mask)
        records.append(dict(name=key,kind=kind,**kw))
    bank=list(manual(split))
    for rgb,ids,row in bank:
        add(cv2.resize(rgb,(384,384),interpolation=cv2.INTER_AREA),cv2.resize(ids,(384,384),interpolation=cv2.INTER_NEAREST),'manual',original=row['name'],flags=row['flags'])
    if split=='train':
        rng=np.random.default_rng(protocol['seed'])
        for i in range(245):
            rgb,ids,row=bank[i%7]
            zoom=rng.uniform(.45,1.16)
            mat=cv2.getRotationMatrix2D((320,320),rng.uniform(-175,175),.6*zoom)
            mat[:,2]+=[-128,-128]+rng.uniform(-45,45,2)
            im=cv2.warpAffine(rgb,mat,(384,384),borderMode=cv2.BORDER_REFLECT)
            mask=cv2.warpAffine(ids,mat,(384,384),flags=cv2.INTER_NEAREST)
            # Suppress reflected copies in out-of-frame regions.
            bg=cv2.resize(cv2.GaussianBlur(rgb[:94,:94],(13,13),0),(384,384))
            if i%3==1:
                bg[:]=rng.integers(110,244,3)
                for _ in range(10):
                    p,q=rng.integers(0,352,2)
                    bg[p:p+32,q:q+32]=rng.integers(0,50)
                    bg[p+6:p+17,q+8:q+25]=216
            valid=cv2.warpAffine(np.ones_like(ids),mat,(384,384))
            if i%3==1:valid=(mask>0)
            im[valid==0]=bg[valid==0]
            if i%4==0:
                dx,dy=rng.integers(128,245,2);w,h=rng.integers(14,70,2)
                im[dy:dy+h,dx:dx+w]=rng.integers(20,245,3)
                mask[dy:dy+h,dx:dx+w]=0
            rgb=np.clip(im*rng.uniform(.83,1.18,3)+rng.normal(0,2,im.shape),0,255).astype('uint8')
            add(rgb,mask,'manual_aug',original=row['name'])
        for k in rng.choice(768,240,replace=False):
            path=D/'train'/f'{k+1:04}'
            im=cv2.imread(str(path)+'.jpg')[:,:,::-1].copy()
            ids=cv2.imread(str(path)+'.png',0)
            if k%2:
                # Crop a real CAD patch, retaining all neighbouring visible surfaces.
                candidates=np.where(np.bincount(ids.ravel())>=128)[0][1:]
                n=rng.choice(candidates)
                y,x=np.where(ids==n);size=rng.integers(155,288)
                a,b=np.clip([int(x.mean()-size/2),int(y.mean()-size/2)],0,384-size)
                im=cv2.resize(im[b:b+size,a:a+size],(384,384))
                ids=cv2.resize(ids[b:b+size,a:a+size],(384,384),interpolation=cv2.INTER_NEAREST)
            add(im,ids,'car',source=int(k))
        old=read(PREV/'train/index.json')
        for family,count in [('geometry',104),('pseudo',44)]:
            for row in rng.choice([r for r in old if r['kind']==family],count,replace=False):
                src=PREV/'train'/row['name']
                add(cv2.imread(str(src)+'.jpg')[:,:,::-1],cv2.imread(str(src)+'.png',0),family,source=row['name'])
    save(folder/'index.json',records)
    print(split,Counter(x['kind'] for x in records))
if __name__=="__main__":
    for split in ['train','dev']:make(split)
