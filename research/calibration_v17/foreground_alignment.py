from geometry import *

def fg_descriptor(a,prob):
    mask=cv2.resize((prob.numpy().reshape(96,96)>.25).astype('uint8'),(384,384),interpolation=cv2.INTER_NEAREST);mask=cv2.dilate(mask,np.ones((9,9),np.uint8));sift=cv2.SIFT_create(nfeatures=1500,contrastThreshold=.015);keys,desc=sift.detectAndCompute(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY),mask)
    if desc is None or len(keys)<16:return descriptor(a)
    return {'points':np.array([k.pt for k in keys],dtype=np.float32).reshape(-1,2),'descriptors':desc,'mask_mode':'learned_foreground'}

def select(query_desc,query_prob,references,original):
    best=None
    for path,desc,prob in references:
        reg=align(query_desc,desc)
        if not reg['success']:continue
        matrix=np.array(reg['matrix'],dtype=np.float32);matrix[:,2]/=4;warped=cv2.warpAffine(prob.numpy().reshape(96,96),matrix,(96,96),flags=cv2.INTER_LINEAR)>.25;q=query_prob.numpy().reshape(96,96)>.25;overlap=float((q&warped).sum()/max(1,(q|warped).sum()));quality=reg['quality']*(.5+overlap)
        if best is None or quality>best[0]:best=(quality,path,reg,overlap)
    if best:return {'reference':best[1],'registration':best[2],'foreground_iou':best[3],'fallback_original':False}
    return {'reference':original['reference'],'registration':original,'foreground_iou':None,'fallback_original':True}
