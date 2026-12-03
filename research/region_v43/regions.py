"""Foreground proposals plus frozen CAD-conditioned visual ranking."""
from common import *
sys.path.insert(0,str(RESEARCH/'alignment_v20'))
from detector20 import Detector
from view20 import SpatialView
def box_from_mask(mask,width=256,height=256,pad=.05):
 ys,xs=np.where(mask)
 if len(xs)<8:return None
 b=np.array([xs.min(),ys.min(),xs.max()+1,ys.max()+1],dtype=float);extent=b[2:]-b[:2];b[:2]-=extent*pad;b[2:]+=extent*pad;b=np.maximum(0,np.minimum(b,256));b*=np.array([width,height,width,height])/256
 return b.tolist()
def overlap(a,b):
 if a is None or b is None:return 0.
 a=np.array(a);b=np.array(b);inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod();return float(inter/max(1e-9,np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter))
class Regions:
 def __init__(self):
  self.detector=Detector().cuda().eval();self.detector.load_state_dict(torch.load(ROOT/'foreground.pt',weights_only=True,map_location='cpu')['state'])
  self.ranker=SpatialView().cuda().eval();self.ranker.load_state_dict(torch.load(RESEARCH/'alignment_v22/results/ranker.pt',weights_only=True,map_location='cpu')['state']);self.banks={}
 @torch.inference_mode()
 def bank(self,key,paths):
  if key not in self.banks:
   arrays=torch.stack([tensor(Image.open(p).convert('RGB').resize((224,224))) for p in paths]);self.banks[key]=torch.cat([self.ranker(x.cuda().float()) for x in arrays.split(24)])
  return self.banks[key]
 @torch.inference_mode()
 def probabilities(self,images):return torch.cat([self.detector(b.cuda().float()).sigmoid().cpu()[:,0] for b in images.split(16)]).numpy()
 @torch.inference_mode()
 def proposals(self,image,prob,threshold):
  binary=cv2.morphologyEx((prob>threshold).astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8));count,label,stats,_=cv2.connectedComponentsWithStats(binary,8)
  ids=sorted(range(1,count),key=lambda k:-stats[k,cv2.CC_STAT_AREA])[:20];crops=[];rows=[]
  for k in ids:
   if stats[k,cv2.CC_STAT_AREA]<8:continue
   m=label==k;ys,xs=np.where(m);left,top,right,bottom=xs.min(),ys.min(),xs.max()+1,ys.max()+1
   side=max(right-left,bottom-top)*1.2;cx=(left+right)/2;cy=(top+bottom)/2;side=max(2,int(round(side)));x=int(round(cx-side/2));y=int(round(cy-side/2));masked=np.where(m[:,:,None],image,238).astype('uint8');crop=np.full((side,side,3),238,np.uint8)
   sx,sy=max(0,x),max(0,y);ex,ey=min(256,x+side),min(256,y+side);crop[sy-y:ey-y,sx-x:ex-x]=masked[sy:ey,sx:ex]
   crops.append(tensor(cv2.resize(crop,(224,224))));rows.append(dict(mask=m,box=box_from_mask(m),mean_probability=float(prob[m].mean())))
  if not crops:return rows
  emb=torch.cat([self.ranker(b.cuda().float()) for b in torch.stack(crops).split(20)])
  for row,z in zip(rows,emb):row['embedding']=z
  return rows
 def choose(self,proposals,bank,gate):
  if not proposals:return None
  scores=(torch.stack([r['embedding'] for r in proposals])@bank.T).max(1).values.detach().cpu().numpy();scores=np.where(np.isfinite(scores),scores,-np.inf);i=int(scores.argmax())
  if scores[i]<gate:return None
  return dict(proposals[i],cad_score=float(scores[i]))
def development_paths(seq):
 man=read(RESEARCH/'alignment_v20/source/templates-development.json')['records'][seq]['templates'];return [(RESEARCH/'alignment_v20'/t['path']).resolve() for t in man if t['roll_quarter_turns']==0]
