"""RGB-only RF mask proposals. No reference crop, correct number, camera annotation or known count."""
from detect21 import *
from evaluate import pair_iou
VIEW21=dict(side=384,tile_ratio=.59,nms=.48,overlap=.79,padding=0.,max_detections=132,
            primary='whole image plus four overlapping tiles, per mask boxes, deduplicate with global coordinates, no count prior',
            location='Bounding box IoU >=.5. Independent one-to-one matching. Count all predictions including false alerts; cannot measure target pose or installation from a tabletop.')
def plans21(w,h):
    result=[(0,0,w,h)]
    tw=math.ceil(w*VIEW21['tile_ratio']);th=math.ceil(h*VIEW21['tile_ratio'])
    for x in (0,w-tw):
        for y in (0,h-th):result.append((x,y,x+tw,y+th))
    return result
def letter21(x):
    h,w=x.shape[:2];side=VIEW21['side']
    s=side/max(w,h);a=round(w*s);b=round(h*s)
    i=(side-a)//2;j=(side-b)//2
    y=np.full((side,side,3),128,'u1')
    y[j:j+b,i:i+a]=cv2.resize(x,(a,b),interpolation=cv2.INTER_AREA if s<=1 else cv2.INTER_LINEAR)
    return y,np.array([i,j,i,j],'f'),np.array([a/w,b/h,a/w,b/h],'f')
def view21(rgb):
    h,w=rgb.shape[:2];frames=[];poses=[]
    for x,y,a,b in plans21(w,h):
        pic,off,scale=letter21(rgb[y:b,x:a])
        frames.append(pic)
        poses.append(((x,y,a,b),off,scale))
    return frames,poses
def deproject21(pred,transforms,wh):
    fullwidth,fullheight=wh
    data=[]
    for index,((scores,masks),(bounds,off,scale))in enumerate(zip(pred,transforms,strict=True)):
        left,top,right,bottom=bounds
        limit=np.array([right-left,bottom-top]*2,'f')
        for score,m in zip(scores,masks.cpu().numpy(),strict=True):
            if m.sum()<12:continue
            x,y,w,h=cv2.boundingRect(m.astype('u1'))
            loc=((np.float32([x,y,x+w,y+h])-off)/scale).clip(0.,limit)
            if min(loc[2:]-loc[:2])<3:continue
            if index>0:
                if (left>0 and loc[0]*scale[0]<3)or(top>0 and loc[1]*scale[1]<3):continue
                if right<fullwidth and (limit[2]-loc[2])*scale[2]<3:continue
                if bottom<fullheight and (limit[3]-loc[3])*scale[3]<3:continue
            box=loc+np.float32([left,top,left,top])
            data.append([*box,score,index])
    return np.asarray(data,'f').reshape(-1,6)
def combine21(p):
    if len(p)==0:return p
    q=p[np.argsort(-p[:,4],kind='stable')]
    boxes=q[:,:4];area=np.prod(boxes[:,2:]-boxes[:,:2],axis=1)
    kept=[];pool=np.ones(len(q),bool)
    for j in range(len(q)):
        if not pool[j]:continue
        kept.append(j)
        if len(kept)>=VIEW21['max_detections']:break
        r=(np.min([boxes[:,2:],np.broadcast_to(boxes[j,2:],(len(boxes),2))],0)-np.maximum(boxes[:,:2],boxes[j,:2])).clip(0)
        inter=r[:,0]*r[:,1]
        overlap=inter/np.minimum(area,area[j])
        iou=inter/(area+area[j]-inter)
        pool[(iou>=VIEW21['nms'])|(overlap>=VIEW21['overlap'])]=False
    return q[kept]
def predict21(net,rgb,cut):
    frames,poses=view21(rgb)
    det=rf21.predictions(net,frames,cut)
    allp=deproject21(det,poses,(rgb.shape[1],rgb.shape[0]))
    selected=combine21(allp)
    return selected,combine21(allp[allp[:,5]==0])
def boxgray21(rgb,boxes):
    if not len(boxes):return np.empty((0,192,192),'u1')
    h,w=rgb.shape[:2];items=[]
    for b in boxes:
        x0,y0=np.floor(b[:2]).astype(int)
        x1,y1=np.ceil(b[2:4]).astype(int)
        a=rgb[max(0,y0):min(h,y1),max(0,x0):min(w,x1)]
        assert a.size>0
        items.append(gray20(a))
    return np.stack(items)
def assignment21(expected,actual):
    iou=pair_iou(expected[:,:4],actual[:,:4])
    if not iou.size:return np.empty(0,'i'),np.empty(0,'i')
    ii,jj=rf21.linear_sum_assignment(-iou-(iou>=.50).astype(float)*(1+min(iou.shape)))
    choose=iou[ii,jj]>=.5
    return ii[choose],jj[choose]
def test21():
    # Independent geometry sanity check on safe dummy rectangles.
    blank=np.full((620,832,3),113,'u1')
    frames,poses=view21(blank);box=np.float32([495.,342.,608.,472.])
    saved=[]
    for (l,t,a,b),off,scale in poses:
        if l<=box[0]and t<=box[1]and a>=box[2]and b>=box[3]:
            left,top,right,bottom=np.round((box-[l,t,l,t])*scale+off).astype(int)
            mask=torch.zeros(1,384,384,dtype=torch.bool);mask[0,top:bottom,left:right]=True
            saved.append((np.float32([.72]),mask))
        else:saved.append((np.empty(0),torch.zeros(0,384,384,dtype=torch.bool)))
    q=deproject21(saved,poses,(832,620))
    assert len(q)==2 and len(combine21(q))==1
    assert np.all(abs(q[:,:4]-box)<1.5)
    i,j=assignment21(box[None],q);assert len(i)==len(j)==1
    assert boxgray21(blank,q).shape==(2,192,192)
    assert not len(assignment21(box[None],q[:0])[0])
    print('21 projection, duplicate and empty predictions OK')
if __name__=='__main__':test21()
