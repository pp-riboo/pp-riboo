"""Fit the 31146 illustrated box matcher using local photos and separated train/dev groups."""
import argparse
import json
import struct
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from train_box_front import rgb

cv.setNumThreads(2)
W,H=480,360
CORNERS=np.float32([[0,0],[W-1,0],[W-1,H-1],[0,H-1]])
SIFT=cv.SIFT_create(1400,3,.024)
SIZE=11


def masks(im, rects):
    out=im.copy()
    for x,y,X,Y in rects:
        h,w=out.shape[:2]
        out[int(y*h):int(np.ceil(Y*h)),int(x*w):int(np.ceil(X*w))]=[122,122,122]
    return out

def prepare_ref(reference):
    # Public front artwork. Exclude set number, brand, corner badge and alternate builds.
    pic=cv.resize(rgb(reference),(640,480))
    front=np.float32([[70,67],[602,20],[597,413],[76,479]])
    M=cv.getPerspectiveTransform(front,CORNERS)
    full=cv.warpPerspective(pic,M,(W,H))
    polygons=[[(111,389),(121,341),(164,297),(177,258),(213,251),(239,242),(262,212),(282,210),(295,290),(293,309),(474,287),(476,339),(313,371),(258,372),(244,396),(112,400)],
              [(264,181),(467,173),(475,177),(492,163),(488,225),(472,230),(424,238),(408,277),(377,295),(315,295),(294,266),(295,244),(356,211),(265,193)]]
    zones=np.zeros((H,W),np.uint8)
    for j,poly in enumerate(polygons):
        pts=cv.perspectiveTransform(np.float32(poly)[None],M)[0]
        cv.fillPoly(zones,[np.rint(pts).astype(np.int32)],j+1)
    pos=[];desc=[];labels=[]
    for scale in (1.,.55):
        pic=cv.resize(full,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
        k,v=SIFT.detectAndCompute(cv.cvtColor(pic,cv.COLOR_RGB2GRAY),None)
        for key,d in zip(k,v):
            x,y=np.float32(key.pt)/scale
            label=zones[min(H-1,round(y)),min(W-1,round(x))]
            if label:
                pos.append((x,y));desc.append(d);labels.append(label)
    return full,(np.float32(pos),np.float32(desc),np.uint8(labels))

def align(im,ref):
    h,w=im.shape[:2]
    k,d=SIFT.detectAndCompute(cv.cvtColor(im,cv.COLOR_RGB2GRAY),None)
    empty=np.zeros(SIZE,np.float32)
    if d is None or len(d)<8:return empty,None
    ps,ds,ids=ref
    matches=cv.BFMatcher().knnMatch(ds,d,k=2)
    candidates=sorted((a.distance/b.distance,a.queryIdx,a.trainIdx) for a,b in matches if b.distance>0 and a.distance<.77*b.distance)
    used=set();pairs=[]
    for _,i,j in candidates:
        if j not in used:pairs.append((i,j));used.add(j)
    if len(pairs)<8:return empty,None
    ii,jj=np.array(pairs).T
    src=ps[ii];dst=np.float32([k[i].pt for i in jj])
    matrix,inlier=cv.findHomography(src,dst,cv.RANSAC,3.2,maxIters=1800,confidence=.995)
    if matrix is None:return empty,None
    quad=cv.perspectiveTransform(CORNERS[None],matrix)[0]
    if not np.isfinite(quad).all() or abs(quad).max()>5*max(w,h) or not cv.isContourConvex(quad) or cv.contourArea(quad,oriented=True)<.009*w*h:return empty,None
    inlier=inlier.ravel().astype(bool)
    # Count distinct spatial cells, so multiple SIFT orientations cannot stand in for vehicle coverage.
    p=src[inlier];classes=ids[ii[inlier]]
    counts=[len(set((int(x//16),int(y//16)) for x,y in p[classes==c])) for c in [1,2]]
    if min(counts)<2:return empty,None
    small=np.diag([48/W,36/H,1])@np.linalg.inv(matrix)
    warped=cv.warpPerspective(im,small,(48,36),borderValue=(0,0,0))
    support=cv.warpPerspective(np.ones((h,w),np.uint8),small,(48,36),flags=cv.INTER_NEAREST)>0
    col=warped.astype(np.float32)/255
    red,green,blue=col.transpose(2,0,1)
    def average(pattern,x0,y0,x1,y1):
        valid=support[y0:y1,x0:x1];vals=pattern[y0:y1,x0:x1]
        return float(vals[valid].mean()) if valid.any() else 0.
    sky=(blue>red+.035)&(green>red+.018)
    sand=(red>blue+.04)&(red>green-.03)
    a=cv.contourArea(cv.convexHull(p))/(W*H)
    features=[np.log1p(counts[0]),np.log1p(counts[1]),np.log1p(inlier.sum()),inlier.mean(),min(1.,a*6),
              average(sky,12,3,36,10),average(sand,5,27,35,34),average(sand,7,12,16,18),
              average(sand,39,15,47,26),average(sky|sand,10,2,37,32),support.mean()]
    return np.float32(features),quad/np.float32([w,h])

def overlap(quad,box):
    if quad is None or box is None:return 0.
    x,y,w,h=box;gt=np.float32([[x,y],[x+w,y],[x+w,y+h],[x,y+h]])
    _,clipped=cv.intersectConvexConvex(np.float32(quad),np.float32([[0,0],[1,0],[1,1],[0,1]]))
    if clipped is None:return 0.
    shared,_=cv.intersectConvexConvex(clipped,gt)
    return max(0.,float(shared/max(.00001,cv.contourArea(clipped)+w*h-shared)))


def samples(rows, split):
    for row in rows:
        if row['split']==split:
            yield row,rgb(row['path'])


def mask_panel(im, box):
    x,y,w,h=box
    height,width=im.shape[:2]
    result=im.copy()
    result[max(0,int((y+.15*h)*height)):min(height,int((y+.56*h)*height)),
           max(0,int(x*width)):min(width,int((x+.23*w)*width))]=np.median(im[::16,::16],axis=(0,1))
    return result

def fit(reference, rows, controls, destination):
    rng=np.random.default_rng(6703);torch.manual_seed(6703)
    front,ref=prepare_ref(reference)
    xs=[];ys=[]
    for r,im in samples(rows,'train'):
        masked=masks(im,r['mask']) if r['mask'] else mask_panel(im,r.get('box',[0,0,1,1]))
        for i in range(10):
            v=masked
            if i:
                ht,wt=v.shape[:2]
                norm=np.float32([[0,0],[1,0],[1,1],[0,1]])*np.float32([wt,ht])
                target=(norm/np.float32([wt,ht])*.80+.10+rng.uniform(-.21,.21,(4,2)))*[wt,ht]
                M=cv.getPerspectiveTransform(norm,target.astype('float32'))
                v=cv.warpPerspective(v,M,(wt,ht),borderValue=(100,108,103))
                if i%3==0:
                    x=rng.integers(wt//2);y=rng.integers(ht//2)
                    v[y:y+ht//3,x:x+wt//3]=[65,65,69]
                v=np.uint8(np.clip(v*rng.uniform(.75,1.2)+rng.uniform(-10,10),0,255))
            feat,quad=align(v,ref)
            if quad is not None and r['target'] and r.get('box'):
                expected=np.float32(r['box'])
                if i:
                    x,y,bw,bh=expected;bound=np.float32([[x,y],[x+bw,y],[x+bw,y+bh],[x,y+bh]])*[wt,ht]
                    b=cv.perspectiveTransform(np.float32(bound)[None],M)[0]/[wt,ht]
                    mn=b.min(0).clip(0,1);expected=np.r_[mn,b.max(0).clip(0,1)-mn]
                if overlap(quad,expected)<.32:xs.append(feat);ys.append(0);continue
            xs.append(feat);ys.append(r['target'] if quad is not None else 0)
    # Synthetic manual-like controls retain the two vehicle drawings and remove packaging context.
    for i in range(48):
        v=np.full_like(front,rng.integers(185,252))
        v[120:266,145:368]=front[120:266,145:368]
        if i%2:v[205:299,45:300]=front[205:299,45:300]
        v=cv.resize(v,None,fx=.45+(i%8)*.1,fy=.45+(i%6)*.1)
        xs.append(align(v,ref)[0]);ys.append(0)
    X=torch.from_numpy(np.stack(xs)).cuda();Y=torch.tensor(ys,dtype=torch.float32,device='cuda')
    net=nn.Linear(SIZE,1).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.025)
    for _ in range(700):
        opt.zero_grad();loss=nn.functional.binary_cross_entropy_with_logits(net(X)[:,0],Y,pos_weight=(1-Y.mean())/Y.mean())
        loss.backward();opt.step()
    w=net.weight.detach().cpu().numpy()[0];b=net.bias.item();neg=[];pos=[]
    for r,im in samples(rows,'dev'):
        for v in (im,masks(im,r['mask']) if r['mask'] else mask_panel(im,r.get('box',[0,0,1,1]))):
            feat,quad=align(v,ref)
            (pos if r['target'] else neg).append(float(feat@w+b) if quad is not None else -99.)
    for f in sorted(controls.glob('*.jpg')):
        feat,quad=align(rgb(f),ref);neg.append(float(feat@w+b) if quad is not None else -99.)
    t=max(0.,max(neg)+.5)
    model=dict(weight=w.tolist(),bias=b,threshold=t,train_presentations=len(Y),train_positive=int(Y.sum()),dev_pos=sum(v>=t for v in pos),dev_npos=len(pos),dev_fp=sum(v>=t for v in neg),dev_nneg=len(neg))

    blob=bytearray(b'BXP1'+struct.pack('<i13f',len(ref[0]),*w,b,t))
    for (x,y),desc,zone in zip(*ref):
        blob.extend(struct.pack('<ffB',x,y,zone)+desc.astype(np.uint8).tobytes())
    destination.write_bytes(blob)
    print(json.dumps({key:value for key,value in model.items() if key!='weight'},indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('controls',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    rows=json.loads(args.manifest.read_text(encoding='utf-8-sig'))
    roles={}
    for row in rows:
        group=row['group']
        if roles.setdefault(group,row['split'])!=row['split']:
            raise ValueError('A source group appears in more than one split')
        row['path']=args.manifest.parent/row['path']
    fit(args.reference,rows,args.controls,args.output)
