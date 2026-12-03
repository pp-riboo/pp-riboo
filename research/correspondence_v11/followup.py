"""Exploratory normal-conditioned spatial CNN after the failed deep v11 round."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from common import *
from network import backbone,image_score,restore96,calibrated
from train import Cache,iou
from decision import group_weights,choose_threshold,aggregate
from model import auc
import time
ARMS2=['conditioned_real','conditioned_plus_sim']

class Head(torch.nn.Module):
    def __init__(self):
        super().__init__();self.net=torch.nn.Sequential(torch.nn.Conv2d(9,16,3,padding=1),torch.nn.SiLU(),torch.nn.Conv2d(16,16,3,padding=1),torch.nn.SiLU(),torch.nn.Conv2d(16,1,1))
    def forward(self,x):return self.net(x)

@torch.inference_mode()
def features(b,q,r,color):
    aa=[q,b.layer2(q)];bb=[r,b.layer2(r)];aa.append(b.layer3(aa[-1]));bb.append(b.layer3(bb[-1]));parts=[]
    for a,z in zip(aa,bb):
        a=F.normalize(a,dim=1);z=F.normalize(z,dim=1);parts.extend([F.interpolate(1-(a*z).sum(1,keepdim=True),(96,96),mode='bilinear',align_corners=False),F.interpolate((a-z).abs().mean(1,keepdim=True),(96,96),mode='bilinear',align_corners=False)])
    parts.append((color[:,:3]-color[:,3:]).abs().mean(1,keepdim=True));a=color[:,:3].mean(1,keepdim=True);z=color[:,3:].mean(1,keepdim=True);parts.append(((a-F.avg_pool2d(a,3,1,1))-(z-F.avg_pool2d(z,3,1,1))).abs());a=F.normalize(aa[1],dim=1);z=F.normalize(bb[1],dim=1);rel=[]
    for ax,sh in [(2,1),(2,-1),(3,1),(3,-1)]:rel.append(((a*a.roll(sh,ax)).sum(1,keepdim=True)-(z*z.roll(sh,ax)).sum(1,keepdim=True)).abs())
    parts.append(F.interpolate(torch.stack(rel).mean(0),(96,96),mode='bilinear',align_corners=False));return torch.cat(parts,1)

def condition(raw,center,scale):return ((raw-center[None,:,None,None])/scale[None,:,None,None]).clamp(-3,6)

@torch.inference_mode()
def evaluate2(m,x,valid,ids):
    m.eval();scores=[];maps=[]
    for j in range(0,len(ids),16):
        ix=ids[j:j+16];p=m(x[ix].cuda().float()).sigmoid()*valid[ix].cuda();scores.append(image_score(p).cpu());maps.append(p.cpu())
    return torch.cat(scores),torch.cat(maps)

def main():
    setup();start=time.monotonic();out=ROOT/'results/followup';out.mkdir(exist_ok=True)
    if (out/'started.json').exists():raise RuntimeError('Existing followup preserved')
    dump(out/'started.json',{'protocol_sha256':sha(ROOT/'followup-protocol.json'),'source_sha256':sha(Path(__file__)),'cuda':True,'device':torch.cuda.get_device_name(),'backbone_frozen':True})
    c=Cache();rows=read(ROOT/'cache/records.json');aligns=read(ROOT/'cache/alignments.json');b=backbone().cuda().requires_grad_(False);raw=[]
    for j in range(0,len(rows),8):
        q,r,color,v=c.batch(range(j,min(j+8,len(rows))),'matched96');raw.append(features(b,q,r,color).half().cpu())
    raw=torch.cat(raw);x=torch.zeros_like(raw);stats={};valid=c.t['valid'][:,1];del b
    for cat in sorted({r['category'] for r in rows}):
        ids=[i for i,r in enumerate(rows) if r['category']==cat];ci=[i for i in ids if rows[i]['role']=='calibration' or (rows[i]['domain']=='synthetic' and rows[i]['label']==0)];assert len(ci) in [10,24]
        color=c.t['color'][ci,1,:3].float();fg=((color.max(1).values-color.min(1).values>.2)|(color.min(1).values>.65)) & (valid[ci,0]>.5);values=raw[ci].float().permute(1,0,2,3).flatten(1)[:,fg.flatten()]
        if values.shape[1]<100:values=raw[ci].float().permute(1,0,2,3).flatten(1)
        center=torch.quantile(values,.5,dim=1);scale=((torch.quantile(values,.75,dim=1)-torch.quantile(values,.25,dim=1))/1.349).clamp_min(torch.tensor([.01,.001,.01,.001,.01,.001,.01,.01,.01]));x[ids]=condition(raw[ids].float(),center,scale).half();stats[cat]={'center':center.tolist(),'scale':scale.tolist(),'support_paths':[rows[i]['path'] for i in ci]}
    torch.save(x,ROOT/'cache/conditioned.pt');dump(out/'feature-normalization.json',stats);y=torch.tensor([r['label'] for r in rows]).float();cats=sorted({r['category'] for r in rows if r['domain']=='real'});seenall=set()
    for idx,held in enumerate(cats):
        dev=cats[(idx+1)%6];ri=[i for i,r in enumerate(rows) if r['domain']=='real' and r['category'] not in [held,dev] and r['role'] in ['fit','test']];si=[i for i,r in enumerate(rows) if r['domain']=='synthetic'];vi=[i for i,r in enumerate(rows) if r['category']==dev and r['role']=='test'];ci=[i for i,r in enumerate(rows) if r['category']==dev and r['role']=='calibration'];wr=group_weights(y[ri],[rows[i]['category'] for i in ri]);ws=group_weights(y[si],[rows[i]['category'] for i in si])
        for arm in ARMS2:
            seed();m=Head().cuda();initial=snapshot(m);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.001);best=None;history=[];seen=set()
            for ep in range(1,21):
                m.train();rn=144 if arm=='conditioned_plus_sim' else 192
                ix=torch.tensor(ri)[torch.multinomial(wr,rn,replacement=True)]
                if rn==144:ix=torch.cat((ix,torch.tensor(si)[torch.multinomial(ws,48,replacement=True)]));ix=ix[torch.randperm(len(ix))]
                seen.update(int(i) for i in ix);losses=[]
                for j in range(0,len(ix),16):
                    ids=ix[j:j+16];v=valid[ids].cuda();target=c.t['mask'][ids].cuda();p=m(x[ids].cuda().float());pos=(target*v).sum();neg=((1-target)*v).sum();pw=(neg/pos.clamp_min(1)).clamp(1,50);pixel=(F.binary_cross_entropy_with_logits(p,target,reduction='none',pos_weight=pw)*v).sum()/v.sum().clamp_min(1);pp=p.sigmoid()*v;positive=y[ids].bool().cuda();dice=1-(2*(pp*target).sum((1,2,3))+1)/((pp+target*v).sum((1,2,3))+1);d=dice[positive].mean() if positive.any() else p.sum()*0;loss=pixel+.5*d+.1*F.binary_cross_entropy(image_score(pp).clamp(1e-5,1-1e-5),y[ids].cuda());opt.zero_grad(set_to_none=True);loss.backward();opt.step();losses.append(float(loss.detach()))
                rawscore,maps=evaluate2(m,x,valid,vi);support,_=evaluate2(m,x,valid,ci);s,center,scale=calibrated(rawscore,support);met=choose_threshold(y[vi],s);loc=float(np.mean([iou(c,i,p) for i,p in zip(vi,maps) if rows[i]['label']]));objective=.5*(loc+met['macro_f1']);key=(objective,met['f2'],-met['false_positive_rate']);history.append({'epoch':ep,'loss':float(np.mean(losses)),'development':met,'iou':loc,'objective':objective})
                if best is None or key>best:
                    best=key;bundle={'state':snapshot(m),'arm':arm,'held':held,'development':dev,'epoch':ep,'threshold':met['threshold'],'development_metrics':met,'development_iou':loc,'development_objective':objective,'trainable_parameters':sum(p.numel() for p in m.parameters()),'max_weight_delta':max(float((v.detach().cpu()-initial[k]).abs().max()) for k,v in m.state_dict().items()),'seen_training_paths':[rows[i]['path'] for i in sorted(seen)],'can_advance':False}
            seenall.update(i for i in seen if rows[i]['domain']=='synthetic');torch.save(bundle,out/f'{arm}-{held}.pt');dump(out/f'{arm}-{held}-history.json',history);print('followup selected',arm,held,bundle['epoch'],round(bundle['development_iou'],3),flush=True);del m,opt
    results={}
    for arm in ARMS2:
        preds=[];supports={}
        for held in cats:
            b=torch.load(out/f'{arm}-{held}.pt',weights_only=True);m=Head().cuda();m.load_state_dict(b['state']);ids=[i for i,r in enumerate(rows) if r['category']==held and r['role']=='test'];ci=[i for i,r in enumerate(rows) if r['category']==held and r['role']=='calibration'];rs,maps=evaluate2(m,x,valid,ids);support,_=evaluate2(m,x,valid,ci);scores,center,scale=calibrated(rs,support);supports[held]={'center':center,'scale':scale,'paths':[rows[i]['path'] for i in ci]}
            for i,rr,s,p in zip(ids,rs,scores,maps):preds.append({'path':rows[i]['path'],'category':held,'label':rows[i]['label'],'raw_map_score':float(rr),'score':float(s),'threshold':b['threshold'],'raw_error':bool(s>b['threshold']),'registration_success':aligns[i]['original_success'],'iou':iou(c,i,p) if rows[i]['label'] else None,'mask_fraction':rows[i]['mask_fraction'],'can_advance':False})
        met=aggregate(preds);met['positive_iou']=float(np.mean([r['iou'] for r in preds if r['label']]));met['by_category']={cat:{**aggregate([r for r in preds if r['category']==cat]),'positive_iou':float(np.mean([r['iou'] for r in preds if r['category']==cat and r['label']]))} for cat in cats};met['accepted_registration']=aggregate([r for r in preds if r['registration_success']]);small=[r for r in preds if r['label'] and r['mask_fraction']<.005];met['small_defects']={'count':len(small),'hits':sum(r['raw_error'] for r in small),'mean_iou':float(np.mean([r['iou'] for r in small]))};results[arm]=met;dump(out/f'{arm}-predictions.json',preds);dump(out/f'{arm}-normal-support.json',supports);print('FOLLOWUP RESULT',arm,met['hits'],met['false_alarms'],round(met['positive_iou'],4),'Pig',met['by_category']['Pig']['hits'],flush=True)
    results['seconds']=round(time.monotonic()-start,2);results['synthetic_unique_seen_full_runs']=len(seenall);dump(out/'metrics.json',results)
if __name__=='__main__':main()
