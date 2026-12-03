from common import *
from network import backbone,features,condition
import time

def main():
    setup();start=time.monotonic();out=ROOT/'cache';out.mkdir(exist_ok=True)
    if (out/'prepared.json').exists():raise RuntimeError('Existing prepared run preserved')
    prior=R/'correspondence_v11/cache';rows=read(prior/'records.json');a=read(prior/'alignments.json');t=torch.load(prior/'targets.pt',weights_only=True);q=np.load(prior/'query.npy',mmap_mode='r');refs=[np.load(prior/'anchor.npy',mmap_mode='r'),np.load(prior/'matched.npy',mmap_mode='r')];b=backbone().cuda().requires_grad_(False);raw=[[],[]]
    for i in range(0,len(rows),8):
        ix=list(range(i,min(i+8,len(rows))));qq=torch.from_numpy(q[ix].copy()).cuda().float()
        for v in [0,1]:rr=torch.from_numpy(refs[v][ix].copy()).cuda().float();color=t['color'][ix,v].cuda().float();raw[v].append(features(b,qq,rr,color).half().cpu())
    raw=[torch.cat(v) for v in raw];anchor,matched=raw;effective_matched=torch.where(t['valid'][:,1].bool(),matched,anchor);protected=torch.maximum(anchor,effective_matched);assert bool((protected>=anchor).all());x=[torch.zeros_like(anchor),torch.zeros_like(anchor)];stats={};valid=t['valid'][:,0];diagnosis={}
    for cat in sorted({r['category'] for r in rows}):
        ids=[i for i,r in enumerate(rows) if r['category']==cat];ci=[i for i in ids if rows[i]['role']=='calibration' or (rows[i]['domain']=='synthetic' and rows[i]['label']==0)];assert len(ci) in [10,24];color=t['color'][ci,0,:3].float();fg=((color.max(1).values-color.min(1).values>.2)|(color.min(1).values>.65)) & (valid[ci,0]>.5);values=anchor[ci].float().permute(1,0,2,3).flatten(1)[:,fg.flatten()]
        if values.shape[1]<100:values=anchor[ci].float().permute(1,0,2,3).flatten(1)
        center=torch.quantile(values,.5,dim=1);scale=((torch.quantile(values,.95,dim=1)-center)/1.645).clamp_min(torch.tensor([.01,.001,.01,.001,.01,.001,.01,.01,.01]));x[0][ids]=condition(matched[ids].float(),center,scale).half();x[1][ids]=condition(protected[ids].float(),center,scale).half();stats[cat]={'center':center.tolist(),'scale':scale.tolist(),'support_paths':[rows[i]['path'] for i in ci]}
        ix=[i for i in ids if rows[i]['label']];mask=t['mask'][ix,0].bool() & (t['valid'][ix,0,0]>.5) & (t['valid'][ix,1,0]>.5);aa=anchor[ix,0].float();mm=matched[ix,0].float();normal=(~t['mask'][ix,0].bool()) & (t['valid'][ix,0,0]>.5) & (t['valid'][ix,1,0]>.5)
        diagnosis[cat]={'domain':rows[ids[0]]['domain'],'positive_images':len(ix),'error_pixels':int(mask.sum()),'error_pixels_suppressed_over20pct':float(((mm<.8*aa)&mask).sum()/mask.sum().clamp_min(1)),'normal_valid_pixels_suppressed_over20pct':float(((mm<.8*aa)&normal).sum()/normal.sum().clamp_min(1)),'anchor_error_cosine_mean':float(aa[mask].mean()),'matched_error_cosine_mean':float(mm[mask].mean()),'protected_error_cosine_mean':float(protected[ix,0].float()[mask].mean()),'protected_below_anchor_pixels':int((protected[ix,0].float()[mask]<aa[mask]).sum())}
    for mode,values in zip(['matched','protected'],x):torch.save(values,out/f'{mode}.pt')
    torch.save({'valid':valid,'matched_valid':valid*t['valid'][:,1],'mask':t['mask'],'full_mask':t['full_mask'],'sizes':t['sizes']},out/'targets.pt');dump(out/'records.json',rows);dump(out/'alignments.json',a);dump(out/'normalization.json',stats)
    domains={}
    for dom in ['real','synthetic']:
        ids=[i for i,r in enumerate(rows) if r['domain']==dom and r['label']];areas=[rows[i]['mask_fraction'] for i in ids];domains[dom]={'positive_count':len(ids),'median_full_mask_fraction':float(np.median(areas)),'small_fraction':float(np.mean(np.array(areas)<.005)),'empty_crop_masks':sum(not bool(t['mask'][i].any()) for i in ids),'registration_fail_fraction':float(np.mean([not a[i]['original_success'] for i in ids]))}
    (ROOT/'results').mkdir(exist_ok=True);dump(ROOT/'results/input-audit.json',{'by_category':diagnosis,'domains':domains,'guarantee':'Protected raw features >= anchor at every pixel/channel, independent of labels. Learned output is not guaranteed monotonic.','audit_uses_labels_only_for_measurement':True});dump(out/'prepared.json',{'seconds':round(time.monotonic()-start,2),'records':len(rows),'protocol_sha256':sha(ROOT/'protocol.json'),'source_sha256':{p.name:sha(p) for p in ROOT.glob('*.py')},'backbone_sha256':sha(R/'lego_mad_v2/weights/resnet18-f37072fd.pth'),'cache_hashes':{n:sha(out/n) for n in ['matched.pt','protected.pt','targets.pt','normalization.json']},'feature_preservation_all_pixels':True});print('PREPARED',json.dumps(domains),flush=True)
if __name__=='__main__':main()
