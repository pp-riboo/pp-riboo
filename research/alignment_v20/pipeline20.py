from view20 import *
from detector20 import Detector

class Pipeline20:
 def __init__(self):
  self.selection=read(ROOT/'results/selection-before-external.json')
  for name,h in self.selection['checkpoints'].items():assert sha(ROOT/'results'/name)==h
  self.detector=Detector().cuda().eval();self.detector.load_state_dict(torch.load(ROOT/'results/detector.pt',weights_only=True,map_location='cpu')['state']);self.encoder=SpatialView().cuda().eval();self.encoder.load_state_dict(torch.load(ROOT/'results/view.pt',weights_only=True,map_location='cpu')['state']);self.references={}
 @torch.inference_mode()
 def reference(self,seq,records):
  if seq not in self.references:
   arrays=[rgb(ROOT/r['path'],224) for r in records];self.references[seq]={'images':arrays,'embeddings':embeddings(self.encoder,torch.stack([tensor(a) for a in arrays])),'mask_descriptors':torch.tensor(np.stack([mask_descriptor(render_mask(a)) for a in arrays]))}
  return self.references[seq]
 @torch.inference_mode()
 def predict(self,path,seq,records):
  a=rgb(path);p=self.detector(tensor(cv2.resize(a,(320,320)))[None].cuda().float()).sigmoid()[0,0].cpu().numpy();v,c,mask,info=make_input(a,p,self.selection['mask_threshold']);q=embeddings(self.encoder,tensor(v)[None])[0];ref=self.reference(seq,records);sim=q@ref['embeddings'].T+self.selection['silhouette_weight']*(torch.from_numpy(mask)@ref['mask_descriptors'].T);k=int(sim.argmax());gate=self.selection['gate'];supported=bool(info['found'] and gate is not None and float(sim[k])>=gate['threshold']);return {'template':k,'similarity':float(sim[k]),'foreground':cv2.resize(p,(256,256)),'crop':info,'view_input':v,'color_crop':c,'reference_crop':ref['images'][k],'view_supported':supported,'can_advance':False}
