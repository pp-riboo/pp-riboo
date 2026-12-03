"""Native RGB bounding-box crops retain pixels missed by segmentation."""
from pathlib import Path
import sys
V49=Path(__file__).resolve().parent
RESEARCH=V49.parent
sys.path.insert(0,str(RESEARCH/'parts_v47_train'))
import common47 as prior
from common47 import torch,np,cv2,Image,F,read,write,sha,setup,snap,tensor


def runtime_resolution(image, mask, long_edge=640):
    """Match inference's full-frame resize before any bbox or context crop."""
    assert image.shape[:2] == mask.shape and image.ndim == 3 and image.shape[2] == 3
    h,w=mask.shape;assert h>0 and w>0
    size=(max(1,round(w*long_edge/max(w,h))),max(1,round(h*long_edge/max(w,h))))
    return cv2.resize(image,size),cv2.resize(mask.astype('uint8'),size,interpolation=cv2.INTER_NEAREST)>0


def context_crop(image, box, expansion=1.2):
    """Box in native pixel coordinates, no foreground erase inside the crop."""
    x1,y1,x2,y2=map(float,box)
    side=max(2,int(round(max(x2-x1,y2-y1)*expansion)))
    left=int(round((x1+x2-side)/2));top=int(round((y1+y2-side)/2))
    h,w=image.shape[:2]
    sx,sy=max(0,left),max(0,top);ex,ey=min(w,left+side),min(h,top+side)
    result=np.full((side,side,3),238,np.uint8)
    if ex>sx and ey>sy:result[sy-top:ey-top,sx-left:ex-left]=image[sy:ey,sx:ex]
    return cv2.resize(result,(224,224))


def load_parent():
    root=RESEARCH/'parts_v47_train';lock=read(root/'frozen.json')
    assert sha(root/'model.pt')==lock['model_sha256']
    model=prior.cnn46.load_model()
    model.load_state_dict(torch.load(root/'model.pt',weights_only=True,map_location='cpu')['state'])
    return model.eval()


def load_context():
    lock=read(V49/'cnn-frozen.json');assert sha(V49/'model.pt')==lock['model_sha256']
    for name,digest in lock['sources'].items():assert sha(V49/name)==digest
    model=load_parent();model.load_state_dict(torch.load(V49/'model.pt',weights_only=True,map_location='cpu')['state'])
    return model.eval()
