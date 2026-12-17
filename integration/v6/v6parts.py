"""Offline shadow evaluator. Does not start services or modify V5."""
import os,sys,json,io,base64,time
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import cv2,numpy as np,torch
from PIL import Image,ImageOps

def focus(rgb):
    h,w=rgb.shape[:2]
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    _,mask=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    k=max(3,round(min(w,h)*.035)|1)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((k,k),'u1'))
    _,_,stats,centers=cv2.connectedComponentsWithStats(mask)
    picks=[]
    for (x,y,a,b,n),(u,v) in zip(stats[1:],centers[1:]):
        if n<w*h*.015 or not (.14<u/w<.86 and .14<v/h<.86):continue
        picks.append((n/(1+12*((u/w-.5)**2+(v/h-.5)**2)),x,y,a,b))
    if not picks:return
    _,x,y,a,b=max(picks)
    pad=int(.13*max(a,b))
    rect=tuple(map(int,(max(0,x-pad),max(0,y-pad),min(w,x+a+pad),min(h,y+b+pad))))
    if (rect[2]-rect[0])*(rect[3]-rect[1])<w*h*.9:return rect

def fuse(v5,result):
    if v5 not in ('normal','error','retake'):return 'unavailable'
    if v5=='error' or result['sites']:return 'error'
    if v5=='normal' and result['first']=='QUIET' and not result['candidates']:return 'normal'
    return 'retake'

def locations(c,e,rgb,stage,rect,turn):
    x,y,r,b=rect
    h,w=rgb.shape[:2]
    a=rgb[y:b,x:r]
    if turn:a=a[::-1,::-1].copy()
    g=c.model37(stage)
    entry=c.catalog()[stage]
    test=c.runone(e,a,stage)
    row=c.process(e,test,a,'',False)
    state=c.classify(row,False,'')
    if not row['alignment']:return 'ANGLE',[]
    img,meta=c.canvas28(a)
    ids=c.expected55(g,test.s.pose)
    _,matches=c.matches(e.detect,a,meta,ids)
    if not matches:return 'ANGLE',[]
    visible=set(entry['slots']).intersection(matches)
    ox,oy=meta['offset']
    dw,dh=meta['dimensions']
    ids=ids[oy:oy+dh,ox:ox+dw]
    img=img[oy:oy+dh,ox:ox+dw]
    regions=[]
    for i,n in enumerate(entry['slots']):
        if entry['uncertain'][i]:continue
        mask=(ids==n).astype('u1')
        interior=cv2.erode(mask,np.ones((3,3),'u1'))>0
        if interior.sum()<40:continue
        poly=max(cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],key=cv2.contourArea)
        pts=(cv2.approxPolyDP(poly,1,True).reshape(-1,2)+.5)/[dw,dh]
        if len(pts)<3:continue
        if turn:pts=1-pts
        norm=((pts*[r-x,b-y]+[x,y])/[w,h]).round(5)
        colors=g.color[g.owner==n]
        if not len(colors):continue
        shade=np.median(colors,axis=0)
        val=img[interior].mean(1)
        uid=entry['ids'][i]
        regions.append(dict(part=uid,design=entry['parts'][i],poly=norm.tolist(),
            rgb=shade.tolist(),area=int(interior.sum()),median=int(np.median(val)),
            upper=int(np.quantile(val,.75)),matched=n in matches,
            neural=bool(visible and state=='REVIEW' and row['suggested']==uid and row['basis']=='neural')))
    # Compare only uniform, nominally neutral surfaces with a larger detected peer.
    for q in regions:
        q['contrast']=False
        peers=[p for p in regions if (p['matched'] or (p['area']>=.02*ids.size and abs(p['median']-np.mean(p['rgb']))<.2*np.mean(p['rgb']) and bool(visible))) and p['rgb']==q['rgb'] and p['area']>=2*q['area']]
        if peers and np.ptp(q['rgb'])<=10 and min(q['rgb'])>=100:
            ref=max(peers,key=lambda p:p['area'])
            q['reference']=ref['part']
            q['reference_level']=ref['median']
            q['contrast']=bool(ref['median']>=90 and q['upper']<.5*ref['median'])
    return state,regions

def overlap(a,b):
    masks=[]
    for site in (a,b):
        mask=np.zeros((384,384),'u1')
        cv2.fillPoly(mask,[np.rint(np.array(site['poly'])*383).astype('i')],1)
        masks.append(mask)
    return float((masks[0]&masks[1]).sum()/max(1,(masks[0]|masks[1]).sum()))

class Parts:
    def __init__(self,core,r3):
        sys.path[:0]=[str(core),str(r3)]
        import core92 as c,raster
        c.triangles35=raster.peel
        c.worker23=lambda:raster
        self.c=c
        self.engine=c.boot()
    @torch.no_grad()
    @torch.jit.optimized_execution(False)
    def inspect(self,raw,stage):
        with Image.open(io.BytesIO(raw),formats=['JPEG','PNG']) as im:
            if max(im.size)>3072 or min(im.size)<128:raise ValueError('dimensions')
            photo=ImageOps.exif_transpose(im).convert('RGB')
            photo.thumbnail((1600,1600))
        w,h=photo.size
        rgb=np.asarray(photo)
        def run(rect,turn=False):
            return locations(self.c,self.engine,rgb,stage,rect,turn)
        full=(0,0,w,h)
        first,regs=run(full)
        views=[first]
        rect=focus(rgb)
        if first in ('ANGLE','LIMIT') and rect:
            state,regs=run(rect)
            views.append(state)
        hits=[q for q in regs if q['neural'] or q['contrast']]
        sites=[]
        if hits:
            other,check=run(full,True)
            views.append(other)
            for q in hits:
                for p in check:
                    if p['part']!=q['part'] or overlap(p,q)<.5:continue
                    if (p['neural'] and q['neural']) or (p['contrast'] and q['contrast'] and p['reference']==q['reference']):
                        sites.append(dict(q,iou=round(overlap(p,q),3),confirmed_by='contrast' if p['contrast'] and q['contrast'] else 'neural'))
        return dict(first=first,views=views,sites=sites,candidates=hits)
