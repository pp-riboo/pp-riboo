"""Photo-only visible part lookup. A tap must have visible RF or independently predicted dense support."""
from pointmodel68 import *
from point54 import frame54,point54,outline54,hit54,cut27,detect27
from camera27 import features27,n_codes27
from match20 import independent_scores20,scales20
from observe28 import canvas28
from inspect47 import chosen47
from types import SimpleNamespace as NS
TEST=D/'taps'
# Gamma and shading tolerant similarity. A material cue may reorder scores but cannot determine geometric shape.
WEIGHTS={'original':(1,0,0,0),'mixed':(0,1,0,0),'dense':(0,0,1,0),'joint':(0,.42,.58,0),
         'stock':(0,.42,.58,.62),'detail':(0,.28,.72,.50),'color':(0,.69,.31,.66)}
def method():
    return dict(plan={k:list(v)for k,v in WEIGHTS.items()},classifier=filehash(RUN/'verified.json'),catalog=filehash(P/'v54/reference.safetensors'),source=src('click68','pointmodel68','point54','camera27'),
        development='One deterministic interior tap per sampled visible development instance on alternating manual dev frames. Rank by .65 top1 + .20 top3 + .15 small top1. No tuning on public reviews.',
        readout='Tap and RGB only. Original 87-ID gather. No step. Require a prior mask or strong multi-scale foreground, no auto-approval. A missing outline must be stated distinctly.',
        automatic=False)
@lru_cache(1)
def active68():
    return restore68()
@lru_cache(1)
def palette68():
    inventory=rd(P/'v19/validated.json')['catalog']
    parts=rd(P/'v41/index.json')['pieces']
    bank=catalog54()
    pal=defaultdict(set)
    for item in parts.values():
        if item['source']=='ldraw':
            rgb=inventory[item['element']]['rgb']
            pal[norm26(item['design'])].add(tuple(bytes.fromhex(rgb)))
    return [np.float32(sorted(pal[k]))/255 for k in bank.keys]
def shade68(rgb,u,v):
    y,x=v,u
    h,w=rgb.shape[:2]
    r=max(2,round(max(w,h)*.005))
    a=rgb[max(y-r,0):y+r+1,max(x-r,0):x+r+1].reshape(-1,3)
    sample=np.float32(np.median(a,axis=0))/255
    def chroma(v):return (v-v.mean(-1,keepdims=True))/(.15+v.mean(-1,keepdims=True))
    ans=[]
    for pal in palette68():
        dist=np.linalg.norm(chroma(pal)-chroma(sample),axis=-1)*1.2+abs(pal.mean(-1)-sample.mean())*.85
        ans.append(-float(dist.min()))
    vec=np.float32(ans)
    return ((vec-vec.mean())/max(.22,vec.std())).clip(-2.2,2.2)
@torch.inference_mode()
def pixel68(e,rgb,x,y):
    b=active68();h,w=rgb.shape[:2]
    u,v=x*w,y*h;dest=[];xy=[]
    for scale in (1.,.57,.30):
        if scale==1:sub=rgb;i=j=0
        else:
            l=round(max(h,w)*scale)
            i=int(np.clip(u-l/2,0,max(0,w-l)));j=int(np.clip(v-l/2,0,max(0,h-l)))
            sub=rgb[j:j+l,i:i+l]
        canvas,meta=canvas28(sub)
        a=(u-i)*meta['scale'][0]+meta['offset'][0];c=(v-j)*meta['scale'][1]+meta['offset'][1]
        dest.extend([canvas,canvas[:,::-1].copy()])
        xy.extend([[a,c],[384-a,c]])
    x0=torch.as_tensor(np.stack(dest),device='cuda').permute(0,3,1,2).float()/255.
    z,fg=b.layer(e.vision.net,x0)
    coords=torch.as_tensor(xy,device='cuda',dtype=torch.float32).reshape(-1,1,1,2)/192.-1.
    vals=F.grid_sample(z,coords,align_corners=False,padding_mode='border')[:,:,0,0]
    f=F.grid_sample(fg,coords,align_corners=False,padding_mode='border')[:,0,0,0].sigmoid()
    weights=vals.new_tensor([.23,.23,.17,.17,.10,.10])
    logits=b.classes(vals)
    selected=logits[:,catalog54().plan['subset']]
    votes=selected.softmax(1)
    result=(selected*weights[:,None]).sum(0)
    return NS(logits=result.cpu().numpy(),conf=float((f*weights).sum()),distribution=(votes*weights[:,None]).sum(0).cpu().numpy())
@torch.inference_mode()
def appearance68(w,h,crop):
    bank=catalog54();refs=bank.manual;known={v:i for i,v in enumerate(n_codes27(h))}
    code=[known.get(k,-1)for k in bank.keys]
    shape=[];aux=[]
    for style in ['raw','mask']:
        enc=features27(w,h,crop,style)
        score=independent_scores20(refs,enc['value'])[0]
        val=scales20(enc['cls'].mean(1))[:,code].clip(-4.,5.)
        val[:,torch.as_tensor(code)<0]=0.
        shape.append(scales20(score[None])[0].numpy());aux.append(val[0].numpy())
    return shape[0],(shape[0]+shape[1])*.375+(aux[0]+aux[1])*.125
def normalize(a):return (a-a.mean())/max(.32,a.std())
@torch.inference_mode()
def features68(engine,rgb,x,y):
    point54(float(x),float(y));col,row=int(x*rgb.shape[1]),int(y*rgb.shape[0])
    p=pixel68(engine,rgb,x,y)
    w,h=engine.vision.backbone,engine.vision.identity
    q=cut27(detect27(w.net,[rgb])[0]['center'])
    hit=hit54(q,col,row)
    has=hit is not None
    ok=has or (p.conf>=.72 and p.distribution.max()>=.10)
    if has:
        outline=outline54(q.masks[hit],q.boxes[hit],col,row,rgb.shape[1],rgb.shape[0])
        original,mix=appearance68(w,h,q.crops[hit:hit+1])
    else:
        outline=[];original=mix=np.zeros_like(p.logits)
    visual=np.stack([original,normalize(mix),normalize(p.logits),shade68(rgb,col,row)],1)
    assert np.isfinite(visual).all()and visual.shape==(87,4)
    return NS(mask=has,ok=bool(ok),outline=outline,v=visual,quality=p.conf)
def rank68(f,name):
    if not f.ok or (name in ('original','mixed')and not f.mask):return []
    values=f.v@np.float32(WEIGHTS[name])
    ids=np.argsort(-values,kind='stable')[:3]
    bank=catalog54()
    return [bank.plan['all'][bank.keys[j]]for j in ids]
def predict68(engine,raw,x,y):
    rule=rd(TEST/'choice.json')
    assert rule['settings']==method()
    rgb=frame54(raw)
    f=features68(engine,rgb,x,y);pred=rank68(f,rule['best'])
    if not pred:notice='이 지점의 부품을 확인할 수 없어요. 부품 안쪽을 누르거나 더 가까이 찍어 주세요.'
    elif f.outline:notice='윤곽과 주변 모양으로 찾은 후보예요. 실제 부품과 대조한 뒤 선택하세요.'
    else:notice='윤곽은 분리하지 못했어요. 누른 위치 주변에서 추정한 후보만 표시합니다.'
    return dict(status='CANDIDATES'if pred else'NO_MASK',automatic=False,product='31146',source='photo_shape',classes=87,
        suggestions=pred,outline=f.outline,notice=notice,method=rule['best'],masked=f.mask)
def grade(rows):
    assert len(rows)
    out={}
    for name in WEIGHTS:
        ranks=np.int32([r['ranks'][name]for r in rows])
        small=np.array([r['small'] for r in rows])
        item=dict(n=len(ranks),top1=int((ranks==1).sum()),top3=int((ranks>=1).sum()),small_n=int(small.sum()),
             small_top1=int(((ranks==1)&small).sum()),shown=int((ranks!=-1).sum()))
        item['merit']=round(.65*item['top1']/len(ranks)+.20*item['top3']/len(ranks)+.15*item['small_top1']/max(1,item['small_n']),6)
        out[name]=item
    return out
def scored(f,code,area):
    def lookup(name):
        pred=rank68(f,name)
        return next((i for i,vs in enumerate(pred,1)if any(norm26(v)==norm26(code) for v in vs)),0)if pred else -1
    return dict(truth=code,mask=f.mask,small=area<160,area=int(area),ranks={name:lookup(name)for name in WEIGHTS})
def development():
    save(TEST/'proposal.json',method())
    data=load68('dev','manual')
    allpts=probes68(data,rd(B/'dev/manual.json')['points'])
    rng=np.random.default_rng(681127);tasks=[]
    for i in range(0,len(data),2):
        pts=allpts[i]
        if pts:tasks.append((i,*pts[int(rng.integers(len(pts)))]))
    save(TEST/'points.json',tasks)
    engine=chosen47();rows=[];t=time.perf_counter()
    for i,code,area,x,y in tasks:
        p=features68(engine,data[i][0],(x+.5)/384,(y+.5)/384)
        rows.append(scored(p,codes[code],area))
        if len(rows)%50==0:print(len(rows),round(time.perf_counter()-t),'s',flush=True)
    save(TEST/'rows.json',rows)
    scores=grade(rows)
    best=max(scores,key=lambda x:scores[x]['merit'])
    save(TEST/'choice.json',dict(settings=method(),scores=scores,best=best))
    print('development',best,[(k,v['top1'],v['top3']) for k,v in scores.items()],flush=True)
def regression():
    cfg=rd(TEST/'choice.json');assert cfg['settings']==method()
    engine=chosen47();rows=[]
    from focus67 import rawpic
    ref=rd(P/'v66/point-score.json')
    answers=[]
    for q in ref:
        p=features68(engine,frame54(rawpic(q['k'])),q['x'],q['y'])
        answers.append(dict(mask=p.mask,pred=rank68(p,cfg['best']),cad=rank68(p,'original')))
    save(TEST/'replay.json',dict(choice=filehash(TEST/'choice.json'),pred=answers))
    for a,b in zip(ref,answers,strict=True):
        assert a['candidates']==b['cad']
        new=next((i for i,c in enumerate(b['pred'],1)if a['code']in c),0)
        rows.append(dict(key=a['k'],truth=a['code'],old=a['rank'],new=new,had_mask=b['mask'],shown=bool(b['pred'])))
    save(TEST/'replay-score.json',rows)
    print('repeat public',len(rows),sum(q['new']==1 for q in rows),sum(q['new']>0 for q in rows),sum(q['shown']for q in rows))
if __name__=='__main__':
    setup()
    if 'dev'in sys.argv:development()
    if 'review'in sys.argv:regression()
