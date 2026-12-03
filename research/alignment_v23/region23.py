from utils23 import *
from geometry21 import crop
from view20 import mask_descriptor

class QualityHead(torch.nn.Module):
 def __init__(self,dimension,outputs=3):
  super().__init__();self.net=torch.nn.Sequential(torch.nn.Linear(dimension,128),torch.nn.ReLU(),torch.nn.Dropout(.15),torch.nn.Linear(128,64),torch.nn.ReLU(),torch.nn.Linear(64,outputs))
 def forward(self,x):return self.net(x)

@torch.inference_mode()
def region_features(p,photo,masks,foreground):
 arrays=[];crops=[];descriptors=[];scalars=[];base=masks[0]>0
 for mask in masks:
  q,cm,A=crop(photo,mask,.5);im=q.copy();im[cm==0]=238;arrays.append(im);crops.append((q,cm,A));descriptors.append(mask_descriptor(cm))
  m=mask>0;yy,xx=np.where(m);area=max(1,m.sum());box=max(1,(xx.max()-xx.min()+1)*(yy.max()-yy.min()+1)) if len(xx) else 1
  intersect=(m&base).sum();scalars.append([m.mean(),float(foreground[m].mean()) if m.any() else 0,float(foreground[m].sum()/max(1e-6,foreground.sum())),intersect/area,intersect/max(1,base.sum()),intersect/max(1,(m|base).sum()),area/box,(xx.max()-xx.min()+1)/256 if len(xx) else 0,(yy.max()-yy.min()+1)/256 if len(yy) else 0,float((xx.mean()/256-.5)**2+(yy.mean()/256-.5)**2) if len(xx) else 1])
 emb=torch.cat([p.ranker(torch.stack([tensor(a) for a in arrays[i:i+32]]).cuda().float()) for i in range(0,len(arrays),32)])
 sim=emb@p.rankrefs.T;values,indices=sim.topk(3,dim=1);ref=F.normalize(p.rankrefs[indices].mean(1),dim=1);md=torch.tensor(np.stack(descriptors),device='cuda');rmd=torch.tensor(np.stack([mask_descriptor(a) for a in p.reference_bank['masks']]),device='cuda');shape=md@rmd.T
 extra=torch.cat([values,shape.topk(3,dim=1).values,shape.gather(1,indices),torch.tensor(scalars,device='cuda')],1)
 features=torch.cat([torch.abs(emb-ref),emb*ref,extra],1).cpu().float()
 return features,crops,sim.topk(3,dim=1).values.mean(1).cpu().numpy()

def labels_for(masks,gt):
 m=masks>0;inter=(m&gt[None]).sum((1,2));coverage=inter/max(1,gt.sum());purity=inter/np.maximum(1,m.sum((1,2)));iou=inter/np.maximum(1,(m|gt[None]).sum((1,2)));return torch.tensor(np.stack([coverage,purity,iou],1),dtype=torch.float32)

def ranking(logits):
 q=logits.sigmoid();return q[:,2]*.5+(q[:,0]*q[:,1])*.5

def model_load(name,outputs):
 ck=torch.load(ROOT/'results'/name,weights_only=True,map_location='cpu');m=QualityHead(ck['dimension'],outputs).cuda().eval();m.load_state_dict(ck['state']);return m,ck
