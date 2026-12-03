from utils24 import *
from detector20 import Detector,infer
from train_detector20 import augment,objective,measure
import time
def main():
 setup();assert read(ROOT/'results/replay-audit.json')['passed'];assert not(ROOT/'results/detector.pt').exists();real=torch.load(ROOT/'cache/real-data.pt',weights_only=True);sdg=torch.load(R/'calibration_v15/cache/sdg.pt',weights_only=True);rows=read(ROOT/'source/real-records.json');tr=[i for i,r in enumerate(rows) if r['split']=='train'];dv=[i for i,r in enumerate(rows) if r['split']=='dev'];st=[i for i,s in enumerate(sdg['splits']) if s=='train'];sv=[i for i,s in enumerate(sdg['splits']) if s=='val'];m=Detector().cuda();m.load_state_dict(torch.load(V20/'results/detector.pt',weights_only=True)['state']);initial=snapshot(m);opt=torch.optim.AdamW([{'params':[p for n,p in m.named_parameters() if n.startswith(('stem','layer'))],'lr':1e-5},{'params':[p for n,p in m.named_parameters() if not n.startswith(('stem','layer'))],'lr':5e-5}],weight_decay=1e-4)
 def evaluate():return {'real':measure(infer(m,real['images'][dv]),real['masks'][dv]),'sdg':measure(infer(m,sdg['images'][sv]),sdg['masks'][sv])}
 before=evaluate();dump(ROOT/'results/detector-before.json',before);best=-1;hist=[];t0=time.perf_counter()
 for epoch in range(1,17):
  train_mode(m);order=np.random.permutation(tr);other=np.random.permutation(st);losses=[]
  for start in range(0,len(order),8):
   ri=order[start:start+8].tolist();si=[int(other[j%len(other)]) for j in range(start,start+len(ri))];x=torch.cat([real['images'][ri],sdg['images'][si]]).cuda().float();y=torch.cat([real['masks'][ri].float(),sdg['masks'][si].float()]).cuda();x,y=augment(x,y,real['backgrounds']);opt.zero_grad(set_to_none=True);loss=objective(m(x),y);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();losses.append(float(loss.detach()))
  metric=evaluate();eligible=metric['real']['mean_iou']>=before['real']['mean_iou']-.02;score=.8*metric['real']['mean_iou']+.2*metric['sdg']['mean_iou'];hist.append({'epoch':epoch,'loss':float(np.mean(losses)),'eligible':eligible,'score':score,**metric});dump(ROOT/'results/detector-history.json',hist)
  if eligible and score>best:
   best=score;state=snapshot(m);torch.save({'state':state,'epoch':epoch,'development':metric,'changed_tensors':[k for k in state if state[k].is_floating_point() and not torch.equal(state[k],initial[k])],'can_advance':False},ROOT/'results/detector.pt')
  print('Replay CNN',epoch,metric,'eligible',eligible,flush=True)
 assert(ROOT/'results/detector.pt').exists();dump(ROOT/'results/detector-training.json',{'epochs':16,'seconds':time.perf_counter()-t0,'parameters':sum(p.numel() for p in m.parameters()),'backbone_finetuned':True,'gpu':torch.cuda.get_device_name(),'initial_checkpoint_sha256':sha(V20/'results/detector.pt'),'checkpoint_sha256':sha(ROOT/'results/detector.pt'),'source_sha256':sha(Path(__file__)),'real_train':len(tr),'sdg_train':len(st),'test_used':False})
if __name__=='__main__':main()
