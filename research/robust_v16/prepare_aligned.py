import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from roi import *
from foreground_alignment import fg_descriptor,select
from geometry import rgb,warp
from matching import tensor
from network import backbone,early,features as residual,condition
from cycle import correct
from small import small_features

def main():
    setup();c=Cache();old=read(R/'pose_v6/results/lego/alignments.json');by={r['path']:i for i,r in enumerate(c.rows)};real=[i for i,r in enumerate(c.rows) if r['domain']=='real'];probs=torch.load(ROOT/'cache/features.pt',weights_only=True)['seg_probs'];rawimages={i:rgb(R/c.rows[i]['path'])[0] for i in real};descriptors={i:fg_descriptor(rawimages[i],probs[i]) for i in real};records=[];base=backbone().cuda().requires_grad_(False);values=torch.zeros(len(c.rows),9,96,96,dtype=torch.float16);valid=torch.zeros(len(c.rows),1,96,96);regions=torch.zeros_like(valid);colors=torch.zeros(len(c.rows),3,96,96,dtype=torch.float16)
    if (ROOT/'cache/aligned-prepared.json').exists():raise RuntimeError('Existing aligned cache preserved')
    for i in real:
        refs=list(dict.fromkeys([old[i]['reference']]+old[i]['candidate_references']));selected=select(descriptors[i],probs[i],[(p,descriptors[by[p]],probs[by[p]]) for p in refs],old[i]);reg=selected['registration'];ridx=by[selected['reference']];a=rawimages[i];r,v=warp(rawimages[ridx],reg)
        with torch.inference_mode():
            q=early(base,tensor(a)).half().float();rf=early(base,tensor(r)).half().float();color=F.interpolate(torch.cat((tensor(a),tensor(r)),1)/255,(96,96),mode='bilinear',align_corners=False).half().float();vv=F.interpolate(torch.from_numpy(v.copy()).float()[None,None].cuda(),(96,96),mode='nearest');rf,rc,moved,point=correct(q,rf,color[:,3:],vv);values[i]=residual(base,q,rf,torch.cat((color[:,:3],rc),1))[0].half().cpu();valid[i]=vv[0].cpu();colors[i]=color[0,:3].half().cpu();regions[i],meta=region(probs[i],probs[ridx],reg,valid[i])
        records.append({'path':c.rows[i]['path'],'reference':selected['reference'],'candidate_references':refs,'registration':reg,'original_success':old[i]['success'],'new_success':reg['success'],'fallback_original':selected['fallback_original'],'foreground_iou':selected['foreground_iou'],**meta,'high_residual_pixels_moved':int((moved&(point>=.25)).sum())})
        if len(records)%100==0:print('foreground registration',len(records),flush=True)
    norm={};x=torch.zeros_like(values)
    for cat in c.cats:
        ids=[i for i in real if c.rows[i]['category']==cat];ci=c.ids(cat,'calibration');color=colors[ci].float();fg=((color.max(1).values-color.min(1).values>.2)|(color.min(1).values>.65))&(valid[ci,0]>.5);v=values[ci].float().permute(1,0,2,3).flatten(1)[:,fg.flatten()]
        if v.shape[1]<100:v=values[ci].float().permute(1,0,2,3).flatten(1)
        center=torch.quantile(v,.5,dim=1);scale=((torch.quantile(v,.95,dim=1)-center)/1.645).clamp_min(torch.tensor([.01,.001,.01,.001,.01,.001,.01,.01,.01]));x[ids]=condition(values[ids].float(),center,scale).half();norm[cat]={'center':center.tolist(),'scale':scale.tolist(),'support_paths':[c.rows[i]['path'] for i in ci]}
    rawall=torch.zeros(len(c.rows),54);rawroi=torch.zeros(len(c.rows),109);rawsmall=torch.zeros(len(c.rows),36)
    for j in range(0,len(real),16):ids=real[j:j+16];xx=x[ids].cuda().float();vv=valid[ids].cuda();rawall[ids]=describe(xx,vv).cpu();rawroi[ids]=roi_describe(xx,vv,regions[ids].cuda()).cpu();rawsmall[ids]=small_features(xx,regions[ids].cuda()).cpu()
    torch.save({'all':rawall,'roi':rawroi,'small':rawsmall,'regions':regions,'valid':valid},ROOT/'cache/aligned-features.pt');dump(ROOT/'results/aligned-records.json',records);dump(ROOT/'results/aligned-normalization.json',norm);dump(ROOT/'cache/aligned-prepared.json',{'protocol_sha256':sha(ROOT/'alignment-protocol.json'),'source_sha256':sha(Path(__file__)),'foreground_alignment_sha256':sha(ROOT/'foreground_alignment.py'),'features_sha256':sha(ROOT/'cache/aligned-features.pt'),'real_images':len(real),'registration_success':sum(r['new_success'] for r in records),'original_registration_success':sum(r['original_success'] for r in records),'high_residual_pixels_moved':sum(r['high_residual_pixels_moved'] for r in records)});print('aligned features complete',flush=True)
if __name__=='__main__':main()
