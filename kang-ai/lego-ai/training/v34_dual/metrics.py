import torch
import torch.distributed as dist
import numpy as np
from archive import require,LABELS
from engine import confusion,forward
@torch.no_grad()
def validate(net,loader,device,w):
    net.eval()
    ys=[];es=[];pred=[];binary=[];all_rows=[];angles=[];probs=[];masks=[];prob=[];total=0.
    for b in loader:
        out,loss=forward(net,b,device,w)
        total+=float(loss)*len(b['id'])
        ys.extend(b['y'].tolist());es.extend(b['error'].tolist())
        probs.extend(out['logits'].softmax(1).tolist())
        pred.extend(out['logits'].argmax(1).tolist())
        binary.extend((out['binary']>=0).long().tolist())
        masks.append(b['mask'].numpy()>0)
        prob.append(out['loc'].sigmoid().cpu().numpy())
        angles.extend(b['angle'].tolist())
        all_rows.extend(b['id'])
    # Contiguous halves, no padding. Compute the confusion matrix, F1 and
    # localization metrics once over both halves in original validation order.
    shard=(ys,es,pred,binary,all_rows,angles,probs,masks,prob,total)
    all_parts=[None,None]
    dist.all_gather_object(all_parts,shard)
    if dist.get_rank()!=0:return None,None
    ys,es,pred,binary,all_rows,angles,probs,masks,prob,total=[a+b for a,b in zip(*all_parts)]
    require(len(all_rows)==len(set(all_rows)),'Repeated validation row')
    y,e,p,z=map(np.asarray,(ys,es,pred,binary))
    full=y>=0; err=y>0
    gt=np.concatenate(masks)
    scores=np.concatenate(prob)
    seg=scores>=.5
    inter=(seg & gt).sum((2,3))
    union=(seg|gt).sum((2,3))
    iou=inter/np.maximum(union,1)
    peak=scores[:,0].reshape(len(y),-1).argmax(1)
    hit=gt[:,0].reshape(len(y),-1)[np.arange(len(y)),peak]
    loc={}
    for j,k in enumerate(['union','expected','actual']):
        visible=err & gt[:,j].any((1,2))
        loc[k]=dict(visible=int(visible.sum()),mean_iou=float(iou[visible,j].mean()) if visible.any() else None)
    loc['peak_hit']=float(hit[err].mean())
    loc['type_and_peak_correct']=float(((p==y)&hit)[err].mean())
    loc['normal_any_patch_alarm']=float(seg[y==0,0].any((1,2)).mean())
    report=dict(loss=total/len(y),four=confusion(y[full],p[full],4),binary=confusion(e,z,2),location=loc)
    report['four_by_angle']={}
    for deg in sorted(set(angles)):
        idx=full & (np.asarray(angles)==deg)
        if idx.any():report['four_by_angle'][str(deg)]=confusion(y[idx],p[idx],4)
    report['selection']=.5*(report['four']['macro_f1']+loc['union']['mean_iou'])
    predictions=[dict(sample_id=uid,angle=angles[i],label=LABELS[y[i]] if full[i] else None,prediction=LABELS[p[i]],
                      probabilities=[round(v,6) for v in probs[i]],binary_truth=int(e[i]),
                      peak_hit=bool(hit[i]) if err[i] else None,binary_prediction=int(z[i]),peak_xy=[int(peak[i]%32),int(peak[i]//32)],
                      union_iou=float(iou[i,0]) if err[i] else None) for i,uid in enumerate(all_rows)]
    return report,predictions
