"""Object-prior matching includes bright white bricks; not true visibility labels."""
from common import *
from geometry import cv2,SIZE,align,warp,descriptor as old_descriptor

def object_mask(a):
    hsv=cv2.cvtColor(a,cv2.COLOR_RGB2HSV);gray=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    center=np.zeros((SIZE,SIZE),np.uint8);cv2.ellipse(center,(192,192),(177,177),0,0,360,1,-1)
    seeds=((((a.min(2)>155)&(hsv[:,:,1]<70))|(hsv[:,:,1]>100))&(center>0)).astype(np.uint8)
    seeds=cv2.morphologyEx(seeds,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8));n,labels,stats,centroids=cv2.connectedComponentsWithStats(seeds)
    values=[]
    for i in range(1,n):
        if stats[i,cv2.CC_STAT_AREA]<80:continue
        distance=float(np.linalg.norm(centroids[i]-np.array([192,192]))/192);value=stats[i,cv2.CC_STAT_AREA]*max(.1,1-distance)
        values.append((i,value))
    mask=np.zeros_like(center)
    if values:
        best=max(v for _,v in values)
        for i,v in values:
            if v>=best*.25:mask[labels==i]=1
        mask=cv2.dilate(mask,np.ones((13,13),np.uint8))*center
    if mask.sum()<SIZE*SIZE*.01:return center,'center_fallback'
    return mask,'bright_white_or_saturated_components'

def descriptor(a):
    mask,mode=object_mask(a);gray=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY);sift=cv2.SIFT_create(nfeatures=700,contrastThreshold=.025);keys,desc=sift.detectAndCompute(gray,mask*255)
    if desc is None or len(keys)<12:return {**old_descriptor(a),'object_mask_mode':mode,'descriptor_fallback':True}
    return {'points':np.array([k.pt for k in keys],dtype=np.float32).reshape(-1,2),'descriptors':desc,'mask_mode':mode,'descriptor_fallback':False}

def choose_many(query_descriptor,reference_descriptors,candidate_ids,k=3):
    trials=[(i,align(query_descriptor,reference_descriptors[i])) for i in candidate_ids];accepted=sorted([(i,a) for i,a in trials if a['success']],key=lambda item:item[1]['quality'],reverse=True)
    if accepted:return accepted[:k]
    i,a=trials[0];return [(i,{**a,'fallback_identity':True})]
