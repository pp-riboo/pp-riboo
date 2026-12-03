"""One-to-one local-cycle check plus high-residual protection, independent of labels."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from common import *
from network import backbone,features,condition
SHIFTS=[(dy,dx) for dy in [-1,0,1] for dx in [-1,0,1]]

@torch.inference_mode()
def costs(a,b,valid):
    an=F.normalize(a,dim=1);bn=F.normalize(b,dim=1);out=[]
    for dy,dx in SHIFTS:
        v=valid.roll((dy,dx),(2,3)).clone()
        if dy>0:v[:,:,:dy]=0
        elif dy<0:v[:,:,dy:]=0
        if dx>0:v[:,:,:,:dx]=0
        elif dx<0:v[:,:,:,dx:]=0
        d=1-(an*bn.roll((dy,dx),(2,3))).sum(1,keepdim=True);out.append(F.avg_pool2d(d,3,1,1)+10*(1-v))
    return torch.cat(out,1)

@torch.inference_mode()
def correct(q,r,color,valid):
    forward=costs(q,r,valid);backward=costs(r,q,valid);best=forward.argmin(1,keepdim=True);back=backward.argmin(1,keepdim=True);sortedcost=forward.topk(2,dim=1,largest=False).values;point=1-(F.normalize(q,dim=1)*F.normalize(r,dim=1)).sum(1,keepdim=True);mutual=torch.zeros_like(valid,dtype=torch.bool);rr=r.clone();cc=color.clone();interior=1-F.max_pool2d(1-valid,3,1,1)
    for k,(dy,dx) in enumerate(SHIFTS):
        reverse_index=SHIFTS.index((-dy,-dx));cycle=back.roll((dy,dx),(2,3))==reverse_index;ok=(best==k)&cycle&((sortedcost[:,1:2]-sortedcost[:,:1])>.003)&(point<.25)&(sortedcost[:,:1]<.20)&(interior>.5)&(valid.roll((dy,dx),(2,3))>.5)
        if dy==0 and dx==0:continue
        mutual|=ok;rr=torch.where(ok,r.roll((dy,dx),(2,3)),rr);cc=torch.where(ok,color.roll((dy,dx),(2,3)),cc)
    assert not bool((mutual & (point>=.25)).any())
    return rr,cc,mutual,point

def main():
    setup();out=ROOT/'cache/cycle';out.mkdir(exist_ok=True)
    if (out/'prepared.json').exists():raise RuntimeError('Existing cycle preparation preserved')
    prior=R/'correspondence_v11/cache';rows=read(ROOT/'cache/records.json');t=torch.load(prior/'targets.pt',weights_only=True);q=np.load(prior/'query.npy',mmap_mode='r');r=np.load(prior/'anchor.npy',mmap_mode='r');b=backbone().cuda().requires_grad_(False);raw=[[],[]];audit=[]
    for j in range(0,len(rows),8):
        ids=list(range(j,min(j+8,len(rows))));qq=torch.from_numpy(q[ids].copy()).cuda().float();rr=torch.from_numpy(r[ids].copy()).cuda().float();color=t['color'][ids,0].cuda().float();valid=t['valid'][ids,0].cuda();changed,rc,moved,point=correct(qq,rr,color[:,3:],valid);anchor=features(b,qq,rr,color);updated=features(b,qq,changed,torch.cat((color[:,:3],rc),1));raw[0].append(anchor.half().cpu());raw[1].append(updated.half().cpu())
        for n,i in enumerate(ids):
            mask=t['mask'][i,0].bool().cuda() & (valid[n,0]>.5);old=anchor[n,0];new=updated[n,0];audit.append({'path':rows[i]['path'],'category':rows[i]['category'],'domain':rows[i]['domain'],'label':rows[i]['label'],'moved_fraction':float(moved[n].float().mean()),'high_residual_pixels_moved':int((moved[n] & (point[n]>=.25)).sum()),'error_pixels':int(mask.sum()),'error_suppressed20_fraction':float(((new<.8*old)&mask).sum()/mask.sum().clamp_min(1)) if rows[i]['label'] else None})
    stats={};raw=[torch.cat(v) for v in raw]
    for mode,values in zip(['anchor','cycle'],raw):
        x=torch.zeros_like(values);stats[mode]={}
        for cat in sorted({r['category'] for r in rows}):
            ids=[i for i,r in enumerate(rows) if r['category']==cat];ci=[i for i in ids if rows[i]['role']=='calibration' or (rows[i]['domain']=='synthetic' and not rows[i]['label'])];color=t['color'][ci,0,:3].float();valid=t['valid'][ci,0,0];fg=((color.max(1).values-color.min(1).values>.2)|(color.min(1).values>.65))&(valid>.5);v=values[ci].float().permute(1,0,2,3).flatten(1)[:,fg.flatten()]
            if v.shape[1]<100:v=values[ci].float().permute(1,0,2,3).flatten(1)
            center=torch.quantile(v,.5,dim=1);scale=((torch.quantile(v,.95,dim=1)-center)/1.645).clamp_min(torch.tensor([.01,.001,.01,.001,.01,.001,.01,.01,.01]));x[ids]=condition(values[ids].float(),center,scale).half();stats[mode][cat]={'center':center.tolist(),'scale':scale.tolist(),'support_paths':[rows[i]['path'] for i in ci]}
        torch.save(x,out/f'{mode}.pt')
    dump(ROOT/'results/cycle-normalization.json',stats);dump(ROOT/'results/cycle-input-audit.json',audit);dump(out/'prepared.json',{'protocol_sha256':sha(ROOT/'cycle-protocol.json'),'source_sha256':sha(Path(__file__)),'high_residual_pixels_moved':sum(r['high_residual_pixels_moved'] for r in audit),'cache_hashes':{n:sha(out/n) for n in ['anchor.pt','cycle.pt']}});print('CYCLE PREPARED',flush=True)
if __name__=='__main__':main()
