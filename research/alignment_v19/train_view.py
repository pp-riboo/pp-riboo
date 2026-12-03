from view_model import *
import time

@torch.inference_mode()
def assess(m,data,rows,geometry,ids,alpha=0.):
 q=embeddings(m,data['images'][ids]);reference={s:embeddings(m,data['references'][s]) for s in sorted({rows[i]['sequence'] for i in ids})};pred=[]
 for j,i in enumerate(ids):
  seq=rows[i]['sequence'];sim=q[j]@reference[seq].T+alpha*(data['masks'][i]@data['reference_masks'][seq].T);k=int(sim.argmax());g=geometry[seq];pred.append({'row':i,'sequence':seq,'template':k,'score':float(sim[k]),'angle':float(angular(np.array(rows[i]['direction']),np.array(g['directions'][k]))),'rotation_error':float(rotation_errors(np.array(rows[i]['rotation'])[None],np.array(g['rotations'][k])[None])[0,0])})
 return {'mean_angle':float(np.mean([p['angle'] for p in pred])),'median_angle':float(np.median([p['angle'] for p in pred])),'within30':float(np.mean([p['angle']<=30 for p in pred])),'mean_rotation_error':float(np.mean([p['rotation_error'] for p in pred]))},pred

def main():
 setup();out=ROOT/'results';assert not(out/'view-start.json').exists();data=torch.load(ROOT/'cache/view-development.pt',weights_only=True);rows=read(ROOT/'view-development-records.json');geometry=read(ROOT/'source/view-geometry-development.json');tr=[i for i,r in enumerate(rows) if r['split']=='train'];dv=[i for i,r in enumerate(rows) if r['split']=='dev'];m=ViewEncoder(pretrained=True).cuda();initial=snapshot(m.encoder);opt=torch.optim.AdamW([{'params':m.encoder.parameters(),'lr':1e-5},{'params':m.projector.parameters(),'lr':3e-4}],weight_decay=1e-4);dump(out/'view-start.json',{'source_sha256':sha(Path(__file__)),'recipe_sha256':sha(ROOT/'recipe.json'),'protocol_sha256':sha(ROOT/'protocol.json'),'train_rows':len(tr),'dev_rows':len(dv),'external_rows':0,'device':torch.cuda.get_device_name(),'trainable_parameters':sum(p.numel() for p in m.parameters())});(out/'view-training-source.py').write_bytes(Path(__file__).read_bytes());target={};best=None;history=[];start=time.perf_counter()
 for i in tr:
  errors=rotation_errors(np.array(rows[i]['rotation'])[None],np.array(geometry[rows[i]['sequence']]['rotations']))[0];positive=np.where(errors<=errors.min()+15)[0];negative=np.where(errors>=max(45.,errors.min()+30))[0];assert len(positive) and len(negative)>=3;target[i]=(positive,negative)
 for epoch in range(1,31):
  train_mode(m);order=np.array(tr)[np.random.permutation(len(tr))];losses=[]
  for startid in range(0,len(order),16):
   ids=order[startid:startid+16].tolist();query=data['images'][ids].cuda().float();refs=[]
   for i in ids:
    pos,neg=target[i];jj=[int(np.random.choice(pos))]+np.random.choice(neg,3,replace=False).tolist();refs.append(data['references'][rows[i]['sequence']][jj])
   refs=torch.stack(refs).cuda().float();gray=torch.rand(len(ids),device='cuda')<.5;query[gray]=query[gray].mean(1,keepdim=True);query=(query*(.7+.6*torch.rand(len(ids),1,1,1,device='cuda'))).clamp(0,255);theta=torch.eye(2,3,device='cuda')[None].repeat(len(ids),1,1);theta[:,:,2]=(torch.rand(len(ids),2,device='cuda')-.5)*.1;query=F.grid_sample(query-238,F.affine_grid(theta,query.shape,align_corners=False),align_corners=False)+238;opt.zero_grad(set_to_none=True);q=m(query);ref=m(refs.flatten(0,1)).reshape(len(ids),4,-1);logits=(q[:,None]*ref).sum(-1)/.1;loss=F.cross_entropy(logits,torch.zeros(len(ids),dtype=torch.long,device='cuda'));assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();losses.append(float(loss.detach()))
  metric,pred=assess(m,data,rows,geometry,dv);key=(-metric['mean_angle'],-metric['mean_rotation_error'],-epoch);history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),**metric})
  if best is None or key>best[0]:best=(key,snapshot(m),epoch,metric)
  print('view',epoch,'dev mean angle',round(metric['mean_angle'],2),'within30',round(metric['within30'],3),flush=True)
 m.load_state_dict(best[1]);deltas=[float((v.cpu()-initial[k]).abs().max()) for k,v in m.encoder.state_dict().items() if v.is_floating_point()];torch.save({'state':best[1],'epoch':best[2],'can_advance':False},out/'view.pt');dump(out/'view-selection.json',{'epoch':best[2],'development':best[3],'sha256':sha(out/'view.pt'),'encoder_changed_tensors':sum(d>0 for d in deltas),'encoder_max_delta':max(deltas),'seconds':time.perf_counter()-start});dump(out/'view-history.json',history);print('view selected',best[2],best[3],flush=True)
if __name__=='__main__':main()
