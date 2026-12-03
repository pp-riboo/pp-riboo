from detector20 import *
import time

def augment(x,y,backgrounds):
 n=len(x);angle=(torch.rand(n,device='cuda')-.5)*.7;scale=.6+.7*torch.rand(n,device='cuda');theta=torch.zeros(n,2,3,device='cuda');theta[:,0,0]=angle.cos()/scale;theta[:,0,1]=-angle.sin()/scale;theta[:,1,0]=angle.sin()/scale;theta[:,1,1]=angle.cos()/scale;theta[:,:,2]=(torch.rand(n,2,device='cuda')-.5)*.4;grid=F.affine_grid(theta,x.shape,align_corners=False);x=F.grid_sample(x-128,grid,align_corners=False)+128;y=F.grid_sample(y,grid,mode='nearest',align_corners=False);flip=torch.rand(n,device='cuda')<.5;x[flip]=x[flip].flip(-1);y[flip]=y[flip].flip(-1);bg=F.interpolate(backgrounds[torch.randint(len(backgrounds),(n,))].cuda().float(),x.shape[-2:],mode='bilinear',align_corners=False);replace=torch.rand(n,device='cuda')<.5;x[replace]=x[replace]*y[replace]+bg[replace]*(1-y[replace]);empty=torch.rand(n,device='cuda')<.25;x[empty]=bg[empty];y[empty]=0;gray=torch.rand(n,device='cuda')<.3;x[gray]=x[gray].mean(1,keepdim=True);return (x*(.7+.6*torch.rand(n,1,1,1,device='cuda'))).clamp(0,255),y

def objective(z,t):
 p=z.sigmoid();valid=t.sum((1,2,3))>0;dice=1-(2*(p*t).sum((1,2,3))+1)/((p+t).sum((1,2,3))+1);pixel=F.binary_cross_entropy_with_logits(z,t,reduction='none');hard=(pixel*(1-t)).flatten(1).topk(int(z.shape[-1]*z.shape[-2]*.1),dim=1).values.mean();return pixel.mean()+.5*(dice[valid].mean() if valid.any() else dice.sum()*0)+.5*hard

def measure(p,y,t=.5):
 mask=p>t;target=y.bool();iou=(mask&target).sum((1,2,3))/(mask|target).sum((1,2,3)).clamp_min(1);bg=(mask&~target).sum((1,2,3))/(~target).sum((1,2,3)).clamp_min(1);rec=(mask&target).sum((1,2,3))/target.sum((1,2,3)).clamp_min(1);return {'mean_iou':float(iou.mean()),'background_fpr':float(bg.mean()),'foreground_recall':float(rec.mean())}

def main():
 setup();out=ROOT/'results';assert not(out/'detector-start.json').exists();rows=read(ROOT/'development-records.json');data=torch.load(ROOT/'cache/development.pt',weights_only=True);tr=[i for i,r in enumerate(rows) if r['split']=='train'];dv=[i for i,r in enumerate(rows) if r['split']=='dev'];m=Detector().cuda();m.load_state_dict(torch.load(R/'alignment_v19/results/detector.pt',weights_only=True,map_location='cpu')['state']);initial=snapshot(m);opt=torch.optim.AdamW([{'params':[p for n,p in m.named_parameters() if n.startswith(('stem','layer'))],'lr':5e-5},{'params':[p for n,p in m.named_parameters() if not n.startswith(('stem','layer'))],'lr':3e-4}],weight_decay=1e-4);dump(out/'detector-start.json',{'source_sha256':sha(Path(__file__)),'recipe_sha256':sha(ROOT/'recipe.json'),'protocol_sha256':sha(ROOT/'protocol.json'),'initial_sha256':sha(R/'alignment_v19/results/detector.pt'),'train_rows':len(tr),'dev_rows':len(dv),'external_rows':0,'gpu':torch.cuda.get_device_name(),'trainable_parameters':sum(p.numel() for p in m.parameters())});best=None;history=[];start=time.perf_counter()
 for epoch in range(1,41):
  train_mode(m);losses=[];order=torch.tensor(tr)[torch.randperm(len(tr))]
  for ids in order.split(16):
   x,y=augment(data['images'][ids].cuda().float(),data['masks'][ids].cuda().float(),data['backgrounds']);opt.zero_grad(set_to_none=True);loss=objective(m(x),y);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();losses.append(float(loss.detach()))
  p=infer(m,data['images'][dv]);metric=measure(p,data['masks'][dv]);key=(metric['mean_iou'],-metric['background_fpr'],-epoch);history.append({'epoch':epoch,'loss':float(np.mean(losses)),**metric})
  if best is None or key>best[0]:best=(key,snapshot(m),epoch,metric)
  print('detector',epoch,metric,flush=True)
 m.load_state_dict(best[1]);p=infer(m,data['images'][dv]);grid=[{'threshold':t,**measure(p,data['masks'][dv],t)} for t in [.4,.5,.6,.7]];chosen=max(grid,key=lambda r:(r['mean_iou'],-r['background_fpr']));delta=[float((v.cpu()-initial[k]).abs().max()) for k,v in m.state_dict().items() if k.startswith(('stem','layer')) and v.is_floating_point()];torch.save({'state':best[1],'epoch':best[2],'can_advance':False},out/'detector.pt');dump(out/'detector-history.json',history);dump(out/'detector-selection.json',{'epoch':best[2],'development':best[3],'threshold':chosen['threshold'],'threshold_grid':grid,'sha256':sha(out/'detector.pt'),'encoder_changed_tensors':sum(d>0 for d in delta),'encoder_max_delta':max(delta),'seconds':time.perf_counter()-start});torch.save(infer(m,data['images']).half(),ROOT/'cache/development-foreground.pt');print('Detector complete',flush=True)

if __name__=='__main__':main()
