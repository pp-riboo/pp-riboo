from utils22 import *
from geometry21 import crop
class Proposals:
 def __init__(self):
  sys.path.insert(0,str(ROOT/'vendor'))
  from segment_anything import sam_model_registry,SamAutomaticMaskGenerator
  sam=sam_model_registry['vit_b'](checkpoint=str(ROOT/'weights/sam_vit_b_01ec64.pth')).cuda().eval()
  self.generator=SamAutomaticMaskGenerator(sam,points_per_side=16,points_per_batch=64,pred_iou_thresh=.88,stability_score_thresh=.90,box_nms_thresh=.7,crop_n_layers=0,min_mask_region_area=64)
 @torch.inference_mode()
 def generate(self,path,photo,foreground):
  key=sha(path)+'-'+sha(Path(__file__))[:12];cache=ROOT/'cache/proposals'/f'{key}.npz';cache.parent.mkdir(exist_ok=True)
  if cache.exists():return np.load(cache)['masks']
  h,w=photo.shape[:2];scale=768/max(h,w);im=cv2.resize(photo,(round(w*scale),round(h*scale)));items=self.generator.generate(im);masks=[main_component(foreground>.4)]
  for threshold in [.25,.5,.75]:
   count,labels,stats,_=cv2.connectedComponentsWithStats((foreground>threshold).astype('uint8'),8)
   for k in range(1,count):
    if stats[k,cv2.CC_STAT_AREA]/foreground.size>.005:masks.append((labels==k).astype('uint8'))
  for r in sorted(items,key=lambda r:-r['predicted_iou']*r['stability_score']):
   mask=cv2.resize(r['segmentation'].astype('uint8'),(256,256),interpolation=cv2.INTER_NEAREST);area=mask.mean()
   if .005<=area<=.85 and not any((mask.astype(bool)&m.astype(bool)).sum()/max(1,(mask.astype(bool)|m.astype(bool)).sum())>.92 for m in masks):masks.append(mask)
   if len(masks)>=48:break
  result=np.stack(masks);np.savez_compressed(cache,masks=result);return result
