from view_model import *
from detector import Detector

class Pipeline:
 def __init__(self,control=False):
  self.selection=read(ROOT/'results/selection-before-external.json');assert sha(ROOT/'results/detector.pt')==self.selection['checkpoints']['detector.pt'];assert sha(ROOT/'results/view.pt')==self.selection['checkpoints']['view.pt'];assert sha(R/'lego_mad_v2/weights/resnet18-f37072fd.pth')==self.selection['checkpoints']['imagenet'];self.detector=Detector().cuda().eval();self.detector.load_state_dict(torch.load(ROOT/'results/detector.pt',weights_only=True,map_location='cpu')['state']);self.kind='imagenet' if control else self.selection['primary']['encoder'];self.alpha=0. if control else self.selection['primary']['silhouette_weight'];self.encoder=ViewEncoder(pretrained=self.kind=='imagenet',project=self.kind=='trained').cuda().eval()
  if self.kind=='trained':self.encoder.load_state_dict(torch.load(ROOT/'results/view.pt',weights_only=True,map_location='cpu')['state'])
  self.references={};self.control=control
 @torch.inference_mode()
 def reference(self,seq,records):
  if seq in self.references:return self.references[seq]
  images=[rgb(ROOT/r['path'],224) for r in records];data={'images':images,'embeddings':embeddings(self.encoder,torch.stack([tensor(a) for a in images])),'mask_descriptors':torch.tensor(np.stack([mask_descriptor(render_mask(a)) for a in images]))};self.references[seq]=data;return data
 @torch.inference_mode()
 def predict(self,photo,seq,records,foreground=None):
  a=rgb(photo);prob=self.detector(tensor(cv2.resize(a,(256,256)))[None].float().cuda()).sigmoid()[0,0].cpu().numpy() if foreground is None else foreground;view,color,mask,info=make_view_input(a,prob);q=embeddings(self.encoder,tensor(view)[None])[0];ref=self.reference(seq,records);sim=q@ref['embeddings'].T+self.alpha*(torch.from_numpy(mask)@ref['mask_descriptors'].T);k=int(sim.argmax());gate=self.selection['gate'];supported=bool(info['found'] and gate is not None and float(sim[k])>=gate['threshold']) if not self.control else False;return {'template':k,'similarity':float(sim[k]),'foreground':prob,'crop':info,'view_input':view,'color_crop':color,'reference_crop':ref['images'][k],'view_supported':supported,'can_advance':False}

def sift_refine(query,reference):
 # Equal-size object crops; preserve v18 SIFT/RANSAC validity checks.
 from baseline18 import descriptor,align,warp
 query=cv2.resize(query,(384,384));reference=cv2.resize(reference,(384,384));reg=align(descriptor(query),descriptor(reference));warped,_=warp(reference,reg);return reg,cv2.resize(warped,(224,224))
