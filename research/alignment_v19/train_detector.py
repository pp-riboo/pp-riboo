from detector import *
import time

def augment(x,y):
 n=len(x);angle=(torch.rand(n,device='cuda')-.5)*.7;scale=.6+.7*torch.rand(n,device='cuda');theta=torch.zeros(n,2,3,device='cuda');theta[:,0,0]=angle.cos()/scale;theta[:,0,1]=-angle.sin()/scale;theta[:,1,0]=angle.sin()/scale;theta[:,1,1]=angle.cos()/scale;theta[:,:,2]=(torch.rand(n,2,device='cuda')-.5)*.4;grid=F.affine_grid(theta,x.shape,align_corners=False);x=F.grid_sample(x-128,grid,align_corners=False,padding_mode='zeros')+128;y=F.grid_sample(y,grid,mode='nearest',align_corners=False);flip=torch.rand(n,device='cuda')<.5;x[flip]=x[flip].flip(-1);y[flip]=y[flip].flip(-1);gray=torch.rand(n,device='cuda')<.4;x[gray]=x[gray].mean(1,keepdim=True);background=torch.rand(n,device='cuda')<.4;colors=torch.rand(n,3,1,1,device='cuda')*255;x[background]=x[background]*y[background]+colors[background]*(1-y[background]);return (x*(.6+.8*torch.rand(n,1,1,1,device='cuda'))).clamp(0,255),y

@torch.inference_mode()
def validate(m,x,y):
 p=infer(m,x);mask=p>.5;target=y.bool();iou=(mask&target).sum((1,2,3))/(mask|target).sum((1,2,3)).clamp_min(1);return {'mean_iou':float(iou.mean()),'iou_at_least_half':float((iou>=.5).float().mean()),'pixel_bce':float(F.binary_cross_entropy(p.clamp(1e-6,1-1e-6),y.float()))}

def main():
 setup();out=ROOT/'results';assert not(out/'detector-start.json').exists();rows=read(ROOT/'development-records.json');data=torch.load(ROOT/'cache/development.pt',weights_only=True);tr=[i for i,r in enumerate(rows) if r['split']=='train'];dv=[i for i,r in enumerate(rows) if r['split']=='dev'];m=Detector().cuda();source=R/'calibration_v15/results/segmentation.pt';m.load_state_dict(torch.load(source,weights_only=True,map_location='cpu')['state']);initial=snapshot(m);dump(out/'detector-start.json',{'source_sha256':sha(Path(__file__)),'initial_sha256':sha(source),'recipe_sha256':sha(ROOT/'recipe.json'),'protocol_sha256':sha(ROOT/'protocol.json'),'device':torch.cuda.get_device_name(),'train_rows':len(tr),'dev_rows':len(dv),'external_rows':0});(out/'detector-training-source.py').write_bytes(Path(__file__).read_bytes());baseline=validate(m,data['images'][dv],data['masks'][dv]);enc=[p for name,p in m.named_parameters() if name.startswith(('stem','layer'))];head=[p for name,p in m.named_parameters() if not name.startswith(('stem','layer'))];opt=torch.optim.AdamW([{'params':enc,'lr':1e-4},{'params':head,'lr':1e-3}],weight_decay=1e-4);best=None;history=[];start=time.perf_counter()
 for epoch in range(1,31):
  train_mode(m);order=torch.tensor(tr)[torch.randperm(len(tr))];losses=[]
  for ids in order.split(16):
   x=data['images'][ids].cuda().float();y=data['masks'][ids].cuda().float();x,y=augment(x,y);opt.zero_grad(set_to_none=True);loss=loss_fn(m(x),y);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();losses.append(float(loss.detach()))
  val=validate(m,data['images'][dv],data['masks'][dv]);key=(val['mean_iou'],-val['pixel_bce'],-epoch);history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),**val})
  if best is None or key>best[0]:best=(key,snapshot(m),epoch,val)
  print('detector',epoch,'devIoU',round(val['mean_iou'],4),flush=True)
 m.load_state_dict(best[1]);deltas=[float((value.cpu()-initial[name]).abs().max()) for name,value in m.state_dict().items() if name.startswith(('stem','layer')) and value.is_floating_point()];torch.save({'state':best[1],'epoch':best[2],'can_advance':False},out/'detector.pt');dump(out/'detector-selection.json',{'epoch':best[2],'development':best[3],'baseline_same_fullframe_resize':baseline,'sha256':sha(out/'detector.pt'),'encoder_changed_tensors':sum(x>0 for x in deltas),'encoder_max_delta':max(deltas),'seconds':time.perf_counter()-start,'trainable_parameters':sum(p.numel() for p in m.parameters())});dump(out/'detector-history.json',history);torch.save(infer(m,data['images']).half(),ROOT/'cache/development-foreground.pt');print('detector selected',best[2],best[3],flush=True)
if __name__=='__main__':main()
