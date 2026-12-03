from utils20 import *

class SpatialView(torch.nn.Module):
 def __init__(self,pretrained=False):
  super().__init__();self.encoder=resnet18(weights=None)
  if pretrained:self.encoder.load_state_dict(torch.load(R/'lego_mad_v2/weights/resnet18-f37072fd.pth',weights_only=True,map_location='cpu'))
  self.encoder.fc=torch.nn.Identity();self.spatial=torch.nn.Conv2d(512,128,1);self.projector=torch.nn.Linear(512+128*9,256)
 def forward(self,x):
  m=self.encoder;x=norm(x);x=m.maxpool(m.relu(m.bn1(m.conv1(x))));x=m.layer4(m.layer3(m.layer2(m.layer1(x))));g=x.mean((2,3));s=F.adaptive_avg_pool2d(self.spatial(x),(3,3)).flatten(1);return F.normalize(self.projector(torch.cat([g,s],1)),dim=1)

@torch.inference_mode()
def embeddings(m,x):
 m.eval();return torch.cat([m(b.cuda().float()).cpu() for b in x.split(32)])

def rotation_errors(a,b):return np.degrees(np.arccos(np.clip((np.einsum('nik,mik->nm',a,b)-1)/2,-1,1)))
def mask_descriptor(mask):
 a=cv2.resize(mask.astype('float32'),(32,32)).reshape(-1);return a/max(np.linalg.norm(a),1e-6)
def render_mask(a):return (a.min(2)<225).astype('float32')
def make_input(image,prob,threshold):
 binary=main_component(prob>threshold).astype('float32');mask=cv2.resize(binary,(image.shape[1],image.shape[0]),interpolation=cv2.INTER_NEAREST);masked=(image*mask[:,:,None]+238*(1-mask[:,:,None])).astype('uint8');view,info=object_crop(masked,binary,224);color,_=object_crop(image,binary,224);mc,_=object_crop(np.repeat((mask*255).astype('uint8')[:,:,None],3,2),binary,224);return view,color,mask_descriptor(mc[:,:,0]/255),info

@torch.inference_mode()
def assess(m,data,rows,geometry,ids,alpha=0.):
 q=embeddings(m,data['images'][ids]);reference={s:embeddings(m,data['references'][s]) for s in sorted({rows[i]['sequence'] for i in ids})};pred=[]
 for j,i in enumerate(ids):
  seq=rows[i]['sequence'];sim=q[j]@reference[seq].T+alpha*(data['masks'][i]@data['reference_masks'][seq].T);k=int(sim.argmax());g=geometry[seq];direction=np.array(rows[i]['direction']);estimate=np.array(g['directions'][k]);pred.append({'row':i,'sequence':seq,'template':k,'score':float(sim[k]),'angle':float(angular(direction,estimate)),'rotation_error':float(rotation_errors(np.array(rows[i]['rotation'])[None],np.array(g['rotations'][k])[None])[0,0]),'opposite_hemisphere':bool(direction[1]*estimate[1]<0 and min(abs(direction[1]),abs(estimate[1]))>np.sin(np.radians(15)))})
 return {'mean_angle':float(np.mean([p['angle'] for p in pred])),'median_angle':float(np.median([p['angle'] for p in pred])),'within30':float(np.mean([p['angle']<=30 for p in pred])),'opposite_hemisphere':sum(p['opposite_hemisphere'] for p in pred),'mean_rotation_error':float(np.mean([p['rotation_error'] for p in pred]))},pred
