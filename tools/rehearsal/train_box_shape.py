"""A second, luminance-only gate for visually suggested boxes. OCR remains independent."""
from pathlib import Path
import argparse,struct,hashlib,json
import numpy as np,torch,cv2
from torch import nn
from torch.nn import functional as F
import train_box_front as old
from train_box_groups import mask,shots,read_model,predict

HEIGHT,WIDTH=36,48
def plane(im):
    h,w=im.shape[:2]
    y=np.minimum(((np.arange(HEIGHT*2)+.5)*h/(HEIGHT*2)).astype(int),h-1)
    x=np.minimum(((np.arange(WIDTH*2)+.5)*w/(WIDTH*2)).astype(int),w-1)
    rgb=im[y[:,None],x]
    gray=(rgb[:,:,0]*.299+rgb[:,:,1]*.587+rgb[:,:,2]*.114).reshape(HEIGHT,2,WIDTH,2).mean((1,3))/255.
    return ((gray-gray.mean())/max(.08,gray.std())).astype("float32")
def views(im):return np.stack([plane(c) for c in old.crops(im)])
def network():
    return nn.Sequential(nn.Conv2d(1,8,5,stride=2),nn.ReLU(),nn.Conv2d(8,12,3,stride=2),nn.ReLU(),
                         nn.AvgPool2d(2),nn.Flatten(),nn.Linear(180,1)).cuda()
def unpack(path):
    raw=path.read_bytes();assert raw[:4]==b"BXC2"
    gate=network();offset=8
    with torch.no_grad():
        for p in gate.parameters():
            data=np.frombuffer(raw,dtype='<f4',count=p.numel(),offset=offset).copy()
            p.copy_(torch.tensor(data).reshape_as(p));offset+=data.nbytes
    assert offset==len(raw)
    return gate,struct.unpack_from('<f',raw,4)[0]
def score(net,img):
    with torch.no_grad():return float(net(torch.tensor(views(img),device="cuda")[:,None]).max())
def fit(a):
    torch.manual_seed(672);rng=np.random.default_rng(672)
    pos,sets,_=old.sources(a.catalog,a.parts)
    tr=shots(a.photos,a.split,"train");dv=shots(a.photos,a.split,"dev")
    pos+= [im for s,_,im in tr if s=="31146"]
    neg=[im for label,im in sets["train"] if label.split()[0] not in {"31128","31134","31140","31147"}]
    real=[im for s,_,im in tr if s!="31146"]
    xx=[];yy=[]
    for i in range(3200):
        label=i%2
        pool=pos if label else (real if rng.random()<.45 else neg)
        img=pool[rng.integers(len(pool))]
        if rng.random()<.4:img=mask(img)
        img=old.augment(img,rng)
        if not label and i%10==0:
            # Disrupt spatial arrangement while preserving target colours and individual textures.
            im=old.augment(pos[rng.integers(len(pos))],rng)
            img=np.concatenate([im[:,50:],im[:,:50]],axis=1)
        xx.append(views(img));yy.append(label)
    x=torch.tensor(np.stack(xx),device="cuda");y=torch.tensor(yy,device="cuda",dtype=torch.float32)
    net=network();opt=torch.optim.AdamW(net.parameters(),lr=.002)
    realpos=[im for s,_,im in dv if s=="31146"];realpos+=list(map(mask,realpos))
    devpos=[old.augment(pos[i%len(pos)],rng) for i in range(120)]
    n=[im for s,_,im in dv if s!="31146"]+[im for _,im in sets["dev"]]
    dn=n+[mask(im) for im in n]+[old.augment(n[i%len(n)],rng) for i in range(120)]
    candidates=[]
    for epoch in range(18):
        for idx in torch.randperm(len(y),device="cuda").split(48):
            raw=net(x[idx].reshape(-1,1,HEIGHT,WIDTH)).view(len(idx),7)
            loss=.75*F.binary_cross_entropy_with_logits(raw.max(1).values,y[idx])+.25*F.binary_cross_entropy_with_logits(raw[:,0],y[idx])
            opt.zero_grad();loss.backward();opt.step()
        if epoch not in (7,12,17):continue
        # This verifier runs after the colour model. Calibrate for sensitivity to legitimate
        # boxes; some negatives may pass this stage alone and still fail the colour gate.
        dp=[score(net,im) for im in devpos]
        rp=[score(net,im) for im in realpos]
        threshold=min(float(np.quantile(dp,.025)),min(rp))-.75
        val=[sum(score(net,im)>=threshold for im in grp) for grp in [realpos,devpos]]
        raw=b"BXC2"+struct.pack('<f',threshold)+b''.join(p.detach().cpu().numpy().astype('<f4').tobytes() for p in net.parameters())
        candidates.append(((val[0],sum(score(net,im)<threshold for im in dn),val[1]),epoch,raw))
    val,epoch,raw=max(candidates,key=lambda t:t[0]);a.shape.write_bytes(raw)
    print('dev masked+unmasked',val,'epoch',epoch+1,'bytes',len(raw),'hash',hashlib.sha256(raw).hexdigest())
def evaluate(a):
    baseline,bt=read_model(a.baseline);color,ct=read_model(a.color);shape,st=unpack(a.shape)
    tests=shots(a.photos,a.split,"fresh")
    _,sets,_=old.sources(a.catalog,a.parts)
    rects=json.loads((a.photos/"masks.json").read_text())
    rows=[]
    for sku,key,image in tests:
        h,w=image.shape[:2]
        x0,y0,x1,y1=rects[key]
        covered=image.copy()
        covered[int(y0*h):int(y1*h),int(x0*w):int(x1*w)]=np.median(image.reshape(-1,3)[::32],axis=0)
        rows.extend([("original",sku,key,image),("masked",sku,key,covered)])
    rows += [('legacy','other',key,im) for key,im in sets['test']]
    rows += [('old-front','31146','review',mask(old.rgb(a.catalog/'box-holdout-02.jpg')))]
    res=[]
    for mode,sku,key,img in rows:
        first=predict(baseline,[img])[0];middle=predict(color,[img])[0];last=score(shape,img)
        res.append(dict(group=mode,sku=sku,id=key,old=bool(first>=bt),new=bool(middle>=ct and last>=st),shape=last))
    for mode in ['masked','original','legacy','old-front']:
        for p in [True,False]:
            r=[i for i in res if i['group']==mode and (i['sku']=='31146')==p]
            if r: print(mode,'pos' if p else 'neg',len(r),sum(x['old'] for x in r),sum(x['new'] for x in r))
    a.shape.with_suffix('.scores.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['fit','test'])
    for k in ('catalog','parts','photos','split','baseline','color','shape'):p.add_argument(k,type=Path)
    a=p.parse_args();(fit if a.mode=='fit' else evaluate)(a)
