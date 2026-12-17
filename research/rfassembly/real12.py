"""Physical transfer. Only RGB and the intact nominal assembly enter the predictor. Never read a camera or defect file."""
from lock12 import *
from pixref12 import oriented12,original12,ref12,CAD12
from madpack11 import geometry11,animal,packet11,LAB
from outside09 import crop9
from remaining09 import D9,C9,F9
REAL12=HOME12/'rgb'
BOUND12=REAL12/'plan.json'
FRAMES12=REAL12/'ready.json'
RPRED12=REAL12/'predictions.json'
RAUDIT12=HOME12/'real-results12.json'
FAMILIES12=['surface1','surface2','surface3','surface4','Pig','Elephant']
def pixels12():
    flat=[]
    for folder,plan,hashes,col,source in [(D9,'external-plan.json','external-hashes.json','model',D9/'photos'),
           (C9,'rgb-plan.json','hashes.json','n',C9),(F9,'cohort.json','hashes.json','model',F9)]:
        # Discard all columns except the model to inspect and local anonymous RGB key.
        model_rgb=[(int(r[col]),r['id'])for r in read09(folder/plan)['rows']]
        for (n,code),sha in zip(model_rgb,read09(folder/hashes),strict=True):
            p=source/(code+'.jpg')
            assert sha09(p)==sha
            flat.append((n,p,sha))
    assert len(flat)==len({s for n,p,s in flat})==230
    return flat
def order12():
    img=pixels12()
    # Hash of RGB only. Do not use scene or defect descriptions for ordering or prediction.
    return {f'surface{n}':sorted([j for j,r in enumerate(img)if r[0]==n],key=lambda i:img[i][2])for n in range(1,5)}
def reference12(n):
    # Z up and right-handed in the publisher OBJ. The legacy renderer scatters axes as (x,z,y).
    (pieces,mid,diag,digest),rows=oriented12(n)
    factor=np.float32([1,1,-1])
    g=[(j,tag,part,x*factor,t,c)for j,tag,part,x,t,c in pieces]
    x,t,_=original12(n)
    actual=np.concatenate([v[face][:,:,[0,2,1]]for j,tag,part,v,face,c in g])
    np.testing.assert_allclose(actual,x[t]*.001,rtol=1.e-6,atol=1.e-8)
    assert len(g)==len(rows)<=32
    return (g,mid*factor,diag,digest),rows
def public12(name):
    if name in ['Pig','Elephant']:
        return handed11(geometry11(name)),animal(name),packet11(name),True
    assert name in FAMILIES12[:4]
    n=int(name[-1])
    photos=pixels12()
    geo,sites=reference12(n)
    rgb=np.stack([crop9(photos[j][1],.68)for j in order12()[name]])
    return geo,sites,rgb,False
@lru_cache(1)
def setting12():
    return dict(mode='Repeated real photo diagnostic. No threshold fitting. CAD reference and anonymous RGB only.',
        code=sha09(A/'real12.py'),correspondence=dependency12(),catalog=sha09(CAD12/'presplit.json'),
        public=[s for i,p,s in pixels12()],schedule=order12(),mad=sha09(LAB/'photos.json'),
        rotation='No reflection after legacy renderer. No ground truth camera.',
        prior='Compare inherited registered 11 and the 12 dev choice under fixed and dev normal budgets. PIXIE has neutral reference material. MAD-Real colors are nominal estimates only.')
def capture_real12():
    if FRAMES12.exists():
        for fam in FAMILIES12:read_real12(fam)
        return
    assert not RPRED12.exists()
    REAL12.mkdir(parents=True,exist_ok=True)
    frozen_file(BOUND12,setting12())
    mark=sha09(BOUND12)
    net,head=load9();oc=load_oc()
    state={}
    for name in FAMILIES12:
        out=REAL12/(name+'.npz')
        link=REAL12/(name+'.json')
        if not link.is_file():
            geo,rows,rgb,known=public12(name)
            a,b=observe12(net,head,oc,'nominal12-'+name,geo,rows,[],rgb,known,True)
            assert np.array_equal(a['im'],b['im']) and np.all(a['rgb_known']==known)
            assert not a['new'].any()
            table=select_keys12(a,TRAINFIELDS12)
            table.update({'raw_'+k:b[k]for k in BASEFIELDS12+['hi','cam']})
            assert all(np.isfinite(v).all()for v in table.values())
            if not out.exists():
                with out.open('xb')as f:np.savez(f,**table)
            else:
                with np.load(out,allow_pickle=False)as ar:
                    for key,val in table.items():np.testing.assert_allclose(val,ar[key],rtol=.001,atol=.002)
            frozen_file(link,dict(plan=mark,frames=len(rgb),shape=len(rows),known=known,file=sha09(out),
                source=hashlib.sha256(rgb.tobytes()).hexdigest()))
            print(name,len(rgb),'observations',len(rows),'nominal sites',known,flush=True)
            del a,b,table,rgb
        assert read09(link)['plan']==mark and read09(link)['file']==sha09(out)
        state[name]=sha09(link)
    frozen_file(FRAMES12,dict(plan=mark,items=state))
def read_real12(name):
    assert name in FAMILIES12 and read09(BOUND12)==setting12()
    mark=read09(FRAMES12);assert mark['plan']==sha09(BOUND12)
    out=REAL12/(name+'.npz')
    link=REAL12/(name+'.json')
    assert sha09(link)==mark['items'][name]and sha09(out)==read09(link)['file']
    with np.load(out,allow_pickle=False)as ar:
        a={k:ar[k]for k in TRAINFIELDS12}
        b={k[4:]:ar[k]for k in ar.files if k.startswith('raw_')}
    return a,b
def settings_real12():
    return dict(decision=sha09(SEAL12),protocol=sha09(BOUND12),source=sha09(FRAMES12),grader=sha09(A/'realgrade12.py'),
        original=sha09(LAB/'blind-scores.json'),audit_only=True,training=False)
def predict_real12():
    cfg=decision12()
    if RPRED12.exists():
        assert read09(RPRED12)['lock']==settings_real12()
        return
    a=[];b=[];sizes=[];metadata=settings_real12()
    for case in FAMILIES12:
        q,base=read_real12(case)
        sizes.append(len(q['im']))
        a.append(q);b.append(select_keys12(base,BASEFIELDS12))
    assert sum(sizes[:4])==230 and sum(sizes[4:])==195
    raw=all12(to_gpu(concat11(b)),to_gpu(concat11(a)))
    frozen_file(RPRED12,dict(lock=metadata,names=FAMILIES12,sizes=sizes,selected=cfg['chosen'],predictions=compact12(raw)))
    print('sealed RGB-only comparison',sizes,sha09(RPRED12),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);cv2.setNumThreads(1)
    if '--pack'in sys.argv:capture_real12()
    if '--predict'in sys.argv:predict_real12()
