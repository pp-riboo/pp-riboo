from utils19 import *
class ViewEncoder(torch.nn.Module):
 def __init__(self,pretrained=False,project=True):
  super().__init__();self.encoder=resnet18(weights=None)
  if pretrained:self.encoder.load_state_dict(torch.load(R/'lego_mad_v2/weights/resnet18-f37072fd.pth',weights_only=True,map_location='cpu'))
  self.encoder.fc=torch.nn.Identity();self.projector=torch.nn.Linear(512,256) if project else torch.nn.Identity()
 def forward(self,x):return F.normalize(self.projector(self.encoder(norm(x))),dim=1)
@torch.inference_mode()
def embeddings(m,x):
 m.eval();return torch.cat([m(b.cuda().float()).cpu() for b in x.split(32)])
def rotation_errors(a,b):
 # a Nx3x3, b Mx3x3, columns are camera axes in world coordinates.
 return np.degrees(np.arccos(np.clip((np.einsum('nik,mik->nm',a,b)-1)/2,-1,1)))
def mask_descriptor(mask):
 a=cv2.resize(mask.astype('float32'),(32,32)).reshape(-1);return a/max(np.linalg.norm(a),1e-6)

def make_view_input(image,prob):
 mask=cv2.resize(prob.astype('float32'),(image.shape[1],image.shape[0]));masked=(image*mask[:,:,None]+238*(1-mask[:,:,None])).clip(0,255).astype('uint8');view,info=object_crop(masked,prob,224);color,_=object_crop(image,prob,224);canvas=np.repeat((mask*255).clip(0,255).astype('uint8')[:,:,None],3,2);mc,_=object_crop(canvas,prob,224);return view,color,mask_descriptor(mc[:,:,0]/255),info

def render_mask(a):
 # Canonical renderer uses exactly238background; no photo-derived segmentation.
 return (a.min(2)<225).astype('float32')
