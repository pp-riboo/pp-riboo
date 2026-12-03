from common import *
def background(d,rng):
 if rng.random()<.5:
  a=d['backgrounds'][int(rng.integers(len(d['backgrounds'])))].permute(1,2,0).numpy();a=cv2.resize(a,(256,256)).copy()
 else:
  color=rng.integers(90,245,size=3);a=np.tile(color,(256,256,1)).astype('uint8')
 if rng.random()<.75:
  # Procedural hard negatives, independent of all evaluation boards/images.
  x,y=rng.integers(0,55,size=2);w,h=rng.integers(150,245,size=2);cv2.rectangle(a,(x,y),(min(255,x+w),min(255,y+h)),tuple(int(v) for v in rng.integers(180,255,size=3)),-1)
  for _ in range(int(rng.integers(3,17))):
   pattern=np.zeros((7,7),np.uint8);pattern[1:6,1:6]=rng.integers(0,2,(5,5),dtype='uint8')*255
   size=int(rng.integers(9,30));patch=cv2.resize(pattern,(size,size),interpolation=cv2.INTER_NEAREST);px,py=rng.integers(0,257-size,size=2);a[py:py+size,px:px+size]=patch[:,:,None]
 return a
def crop_object(d,idx):
 a=d['images'][idx].permute(1,2,0).numpy();m=d['masks'][idx,0].numpy();ys,xs=np.where(m)
 if len(xs)==0:return a,m
 return a[ys.min():ys.max()+1,xs.min():xs.max()+1],m[ys.min():ys.max()+1,xs.min():xs.max()+1]
def paste(a,mask,target,d,idx,rng,is_target):
 obj,m=crop_object(d,idx);side=int(rng.integers(38,145));scale=side/max(m.shape);size=(max(2,round(m.shape[1]*scale)),max(2,round(m.shape[0]*scale)))
 obj=cv2.resize(obj,size);m=cv2.resize(m,size,interpolation=cv2.INTER_NEAREST)>0
 if rng.random()<.5:obj=obj[:,::-1].copy();m=m[:,::-1].copy()
 x=int(rng.integers(0,257-size[0]));y=int(rng.integers(0,257-size[1]));region=a[y:y+size[1],x:x+size[0]];region[m]=obj[m]
 mask[y:y+size[1],x:x+size[0]][m]=1;target[y:y+size[1],x:x+size[0]][m]=int(is_target)
def other_index(d,pool,label,rng):
 for _ in range(100):
  i=int(pool[int(rng.integers(len(pool)))])
  if int(d['labels'][i])!=label:return i
 raise ValueError('No distinct object in split')
def batch(d,ids,pool,rng,composite_only=False):
 images=[];targets=[];ordinary=[];refs=[]
 for idx in ids:
  idx=int(idx);label=int(d['labels'][idx]);absent=rng.random()<.2
  if not composite_only and rng.random()<.3:
   a=d['images'][idx].permute(1,2,0).numpy().copy();allmask=d['masks'][idx,0].numpy().copy();target=allmask.copy()
   if absent:label=int(d['labels'][other_index(d,pool,label,rng)]);target[:]=0
  else:
   a=background(d,rng);allmask=np.zeros((256,256),np.uint8);target=allmask.copy()
   objects=[(other_index(d,pool,label,rng),False) for _ in range(int(rng.integers(1,3)))]
   if not absent:objects.append((idx,True))
   rng.shuffle(objects)
   for j,is_target in objects:paste(a,allmask,target,d,j,rng,is_target)
  a=np.clip(a.astype('float32')*rng.uniform(.8,1.2)+rng.normal(0,1,a.shape),0,255).astype('uint8')
  images.append(tensor(a));targets.append(torch.from_numpy(target.copy())[None]);ordinary.append(torch.from_numpy(allmask.copy())[None]);refs.append(d['references'][label])
 return torch.stack(images),torch.stack(targets),torch.stack(ordinary),torch.stack(refs)
