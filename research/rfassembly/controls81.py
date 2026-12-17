"""Camera and exposure stress test. Only normal training inputs, no real images exported."""
from witness81 import *
def aug(rgb,i):
    # In-memory training input jitter, deliberately small pose and exposure changes.
    h,w=rgb.shape[:2];sign=(1 if i%2 else -1)
    mat=cv2.getRotationMatrix2D((w*.5,h*.5),sign*3.,.96)
    mat[:,2]+=[w*.014,h*-.018]
    raw=cv2.warpAffine(rgb,mat,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101)
    raw=np.uint8((raw.astype('f')*(1.+sign*np.float32([.06,.09,.12]))+sign*2).clip(0,255))
    enc=cv2.imencode('.jpg',raw[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,83])[1]
    return cv2.imdecode(enc,cv2.IMREAD_COLOR)[:,:,::-1].copy()
def main():
    assert rd(WIT/'method.json')['source']==src('surface81','normal81','witness81')
    design=filehash(WIT/'method.json')
    e=start();idx=index_bank(e)
    count=Counter()
    for f in fetch('train'):
        if f.truth.kind!='normal':continue
        rgb=aug(f.hi,count['tested'])
        sample=runone(e,rgb,f.stage)
        r,rows=advise(e,sample,rgb,idx)
        count['tested']+=1
        count['comparable']+=int(len(rows)>=2)
        count['old']+=int(bool(sample.response['suggested']))
        count['new']+=int(bool(r['suggested']))
        count['extra_marks']+=int(r['basis']=='reference')
        count['disputes']+=int(r['basis']=='disagree')
        if count['tested']%8==0:print('normal stress',dict(count),flush=True)
    d=dict(design=design,code=src('controls81'),test='27 distinct normal training crops with in-memory exposure, rotation, displacement, zoom and JPEG perturbation, re-estimated camera. They can match their own original. Only a stress control, not new real photos.',counts=dict(count),automatic=False)
    print(d['counts'],flush=True)
    freeze(WIT/'perturbed.json',d)
if __name__=='__main__':main()
