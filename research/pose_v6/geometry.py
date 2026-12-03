"""Deterministic approximate 2D registration; rejects weak or implausible fits."""
from common import *
sys.path.insert(0,str(ROOT/'.deps'))
import cv2
cv2.setNumThreads(1)
SIZE=384

def crop_box(size):
    w,h=size;s=int(min(w,h)*.8);x=(w-s)//2;y=(h-s)//2;return x,y,x+s,y+s
def rgb(path):
    with Image.open(path) as im:
        im=ImageOps.exif_transpose(im).convert('RGB');size=im.size
        return np.array(im.crop(crop_box(size)).resize((SIZE,SIZE),Image.Resampling.BILINEAR),copy=True),size
def descriptor(a):
    gray=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY);hsv=cv2.cvtColor(a,cv2.COLOR_RGB2HSV)
    center=np.zeros(gray.shape,np.uint8);cv2.ellipse(center,(SIZE//2,SIZE//2),(int(SIZE*.39),int(SIZE*.39)),0,0,360,255,-1)
    mask=(((hsv[:,:,1]>40)|(gray<70))&(center>0)).astype(np.uint8)*255
    mask=cv2.dilate(mask,np.ones((9,9),np.uint8));mask=cv2.bitwise_and(mask,center)
    sift=cv2.SIFT_create(nfeatures=700,contrastThreshold=.025)
    keys,desc=sift.detectAndCompute(gray,mask)
    mode='color_dark_center'
    if desc is None or len(keys)<16:keys,desc=sift.detectAndCompute(gray,center);mode='center_fallback'
    return {'points':np.array([k.pt for k in keys],dtype=np.float32).reshape(-1,2),'descriptors':desc,'mask_mode':mode}
def align(query,reference):
    failed={'success':False,'matrix':[[1.,0.,0.],[0.,1.,0.]],'inliers':0,'matches':0,'reason':'insufficient_descriptors'}
    q=query['descriptors'];r=reference['descriptors']
    if q is None or r is None or len(q)<2 or len(r)<8:return failed
    pairs=cv2.BFMatcher(cv2.NORM_L2).knnMatch(r,q,k=2)
    good=[p[0] for p in pairs if len(p)==2 and p[0].distance<.75*p[1].distance]
    unique={}
    for m in sorted(good,key=lambda m:m.distance):unique.setdefault(m.trainIdx,m)
    good=list(unique.values());failed['matches']=len(good)
    if len(good)<8:return {**failed,'reason':'insufficient_matches'}
    src=np.array([reference['points'][m.queryIdx] for m in good],np.float32);dst=np.array([query['points'][m.trainIdx] for m in good],np.float32)
    cv2.setRNGSeed(SEED)
    matrix,inlier=cv2.estimateAffine2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=3,maxIters=2000,confidence=.99,refineIters=10)
    if matrix is None or not np.isfinite(matrix).all():return {**failed,'reason':'no_transform'}
    goodmask=inlier.ravel().astype(bool);n=int(goodmask.sum());failed['inliers']=n;ratio=n/len(good)
    if n<6 or ratio<.4:return {**failed,'reason':'weak_inlier_support'}
    points=dst[goodmask];coverage=float(np.prod(points.max(0)-points.min(0))/(SIZE*SIZE))
    singular=np.linalg.svd(matrix[:,:2],compute_uv=False)
    if np.linalg.det(matrix[:,:2])<=0 or singular.min()<.6 or singular.max()>1.6 or singular.max()/singular.min()>2 or coverage<.015:return {**failed,'reason':'implausible_geometry'}
    valid=cv2.warpAffine(np.ones((SIZE,SIZE),np.uint8),matrix,(SIZE,SIZE),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
    if valid.mean()<.75:return {**failed,'reason':'insufficient_overlap'}
    projected=src@matrix[:,:2].T+matrix[:,2];before=np.linalg.norm(src[goodmask]-dst[goodmask],axis=1);after=np.linalg.norm(projected[goodmask]-dst[goodmask],axis=1)
    return {'success':True,'matrix':matrix.tolist(),'matches':len(good),'inliers':n,'inlier_ratio':ratio,'coverage':coverage,'valid_fraction':float(valid.mean()),'median_error_before_px':float(np.median(before)),'median_error_after_px':float(np.median(after)),'quality':float(n*ratio*np.sqrt(coverage)),'reason':'accepted_2d_affine'}
def warp(a,result):
    matrix=np.array(result['matrix'],np.float64)
    image=cv2.warpAffine(a,matrix,(SIZE,SIZE),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    valid=cv2.warpAffine(np.ones((SIZE,SIZE),np.uint8),matrix,(SIZE,SIZE),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
    return image,valid
def choose(query_descriptor,reference_descriptors,candidate_ids):
    trials=[(i,align(query_descriptor,reference_descriptors[i])) for i in candidate_ids]
    accepted=[item for item in trials if item[1]['success']]
    if accepted:return max(accepted,key=lambda item:item[1]['quality'])
    i,result=trials[0];return i,{**result,'fallback_identity':True}
def restore(p,size):
    w,h=size;left,top,right,bottom=crop_box(size);x1,y1,x2,y2=[round(left/w*96),round(top/h*96),round(right/w*96),round(bottom/h*96)]
    full=torch.zeros(1,96,96);full[:,y1:y2,x1:x2]=F.interpolate(p.reshape(1,1,48,48),size=(y2-y1,x2-x1),mode='bilinear',align_corners=False)[0];return full
