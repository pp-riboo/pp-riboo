from view20 import *
import time

def main():
 setup();out=ROOT/'results';assert not(out/'view-start.json').exists();data=torch.load(ROOT/'cache/views.pt',weights_only=True);rows=read(ROOT/'view-records.json');geometry=read(ROOT/'source/view-geometry-development.json');tr=[i for i,r in enumerate(rows) if r['split']=='train'];dv=[i for i,r in enumerate(rows) if r['split']=='dev'];m=SpatialView(pretrained=True).cuda();initial=snapshot(m.encoder);head=list(m.spatial.parameters())+list(m.projector.parameters());opt=torch.optim.AdamW([{'params':m.encoder.parameters(),'lr':2e-5},{'params':head,'lr':3e-4}],weight_decay=1e-4);dump(out/'view-start.json',{'source_sha256':sha(Path(__file__)),'recipe_sha256':sha(ROOT/'recipe.json'),'protocol_sha256':sha(ROOT/'protocol.json'),'train_rows':len(tr),'dev_rows':len(dv),'external_rows':0,'trainable_parameters':sum(p.numel() for p in m.parameters()),'gpu':torch.cuda.get_device_name()});target={};best=None;history=[];start=time.perf_counter()
 for i in tr:
  seq=rows[i]['sequence'];g=geometry[seq];rot=rotation_errors(np.array(rows[i]['rotation'])[None],np.array(g['rotations']))[0];pos=np.where(rot<=rot.min()+10)[0];neg=np.where(rot>=max(45.,rot.min()+20))[0];near=int(rot.argmin());sim=(data['reference_masks'][seq][near]@data['reference_masks'][seq].T).numpy();hard=sorted(neg.tolist(),key=lambda k:-sim[k]);d=np.array(g['directions']);q=np.array(rows[i]['direction']);opposite=[j for j in neg if d[j,1]*q[1]<0];opposite.sort(key=lambda k:-(d[k,[0,2]]@q[[0,2]])/max(np.linalg.norm(d[k,[0,2]])*np.linalg.norm(q[[0,2]]),1e-6));assert len(opposite)>=2;target[i]=(pos,neg,hard,opposite)
 for epoch in range(1,41):
  train_mode(m);order=np.array(tr)[np.random.permutation(len(tr))];losses=[]
  for startid in range(0,len(order),12):
   ids=order[startid:startid+12].tolist();query=data['images'][ids].clone();usegt=torch.rand(len(ids))<.5;query[usegt]=data['gt_train_images'][ids][usegt];query=query.cuda().float();references=[]
   for i in ids:
    pos,neg,hard,opposite=target[i];chosen=[]
    for pool in [hard[:8],opposite[:8]]:
     available=[int(j) for j in pool if int(j) not in chosen];chosen.extend(np.random.choice(available,min(2,len(available)),replace=False).tolist())
    rest=[int(j) for j in neg if int(j) not in chosen];chosen.extend(np.random.choice(rest,7-len(chosen),replace=False).tolist());jj=[int(np.random.choice(pos))]+chosen;references.append(data['references'][rows[i]['sequence']][jj])
   ref=torch.stack(references).cuda().float();gray=torch.rand(len(ids),device='cuda')<.3;query[gray]=query[gray].mean(1,keepdim=True);query=(query*(.8+.4*torch.rand(len(ids),1,1,1,device='cuda'))).clamp(0,255);opt.zero_grad(set_to_none=True);q=m(query);r=m(ref.flatten(0,1)).reshape(len(ids),8,-1);cos=(q[:,None]*r).sum(-1);loss=F.cross_entropy(cos/.07,torch.zeros(len(ids),dtype=torch.long,device='cuda'))+.5*F.relu(.15-cos[:,0]+cos[:,1:].max(1).values).mean();assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();losses.append(float(loss.detach()))
  metric,pred=assess(m,data,rows,geometry,dv);key=(-metric['mean_angle'],-metric['mean_rotation_error'],-epoch);history.append({'epoch':epoch,'loss':float(np.mean(losses)),**metric})
  if best is None or key>best[0]:best=(key,snapshot(m),epoch,metric)
  print('view',epoch,metric,flush=True)
 m.load_state_dict(best[1]);delta=[float((v.cpu()-initial[k]).abs().max()) for k,v in m.encoder.state_dict().items() if v.is_floating_point()];torch.save({'state':best[1],'epoch':best[2],'can_advance':False},out/'view.pt');dump(out/'view-history.json',history);dump(out/'view-selection.json',{'epoch':best[2],'development':best[3],'sha256':sha(out/'view.pt'),'encoder_changed_tensors':sum(d>0 for d in delta),'encoder_max_delta':max(delta),'seconds':time.perf_counter()-start});print('Spatial view training complete',flush=True)

if __name__=='__main__':main()
