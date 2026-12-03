from crossfit import *
POLICIES=['standard','cal10','reference_bank']

def feature_source(family):
    source=R/('calibration_v15' if family=='v15' else 'robust_v16');f=torch.load(source/'cache/aligned-features.pt',weights_only=True);raw=f['roi'] if family=='v15' else torch.cat([f['all'],f['roi'],f['small']],1);registry={r['path']:r for r in read(source/'results/aligned-records.json')};return source,raw,registry

def bank_ids(c,registry,cat):
    by={r['path']:r for r in c.rows};ids=[];seen=set()
    for i in c.ids(cat,'fit'):
        r=c.rows[i];a=registry[r['path']]
        if not a['new_success']:continue
        assert r['label']==0
        assert all(by[ref]['sha256']!=r['sha256'] for ref in a['candidate_references'])
        if r['sha256'] not in seen:ids.append(i);seen.add(r['sha256'])
    assert len(ids)>=20
    return ids

def attach_support(b,c,raw,registry,cat):
    normal=c.ids(cat,'calibration');bank=bank_ids(c,registry,cat);b.update(normal_features=raw[normal],normal_support_paths=[c.rows[i]['path'] for i in normal],bank_features=raw[bank],bank_paths=[c.rows[i]['path'] for i in bank]);return b

def support_logits(b,policy):
    cal=b['normal_features']
    if policy=='reference_bank':return logits(b,b['bank_features'],cal)
    assert policy=='cal10'
    return torch.cat([logits(b,cal[i:i+1],torch.cat((cal[:i],cal[i+1:]))) for i in range(len(cal))])

def rank_score(query,normal):
    tail=(1+(normal[:,None]>=query[None,:]).sum(0)).double()/(len(normal)+1)
    return 1-tail

def scores(members,raw,policy):
    if policy=='standard':return torch.stack([normalized_logits(b,raw) for b in members]).mean(0).sigmoid()
    query=torch.stack([logits(b,raw,b['normal_features']) for b in members]).mean(0);normal=torch.stack([support_logits(b,policy) for b in members]).mean(0);return rank_score(query,normal)

def choose_rank(rows):
    y=torch.tensor([r['label'] for r in rows]);s=torch.tensor([r['score'] for r in rows],dtype=torch.double);cats=sorted({r['category'] for r in rows});best=None
    for alpha in [0.,.05,.1,.15,.2]:
        threshold=1-alpha;met=metrics(y,s,threshold);per={cat:metrics(y[[r['category']==cat for r in rows]],s[[r['category']==cat for r in rows]],threshold) for cat in cats}
        if met['false_positive_rate']>.2+1e-9 or max(v['false_positive_rate'] for v in per.values())>.4+1e-9:continue
        value=float(np.mean([2*v['hits']/max(1,v['hits']+v['missing']+v['false_alarms']) for v in per.values()]));key=(value,-met['false_positive_rate'],-alpha)
        if best is None or key>best[0]:best=(key,{**met,'mean_work_f1':value,'alpha':alpha,'by_category':per})
    assert best is not None
    return best

def summarize17(pred):
    result=summarize15(pred);result['raw_ranking_auc']=float(np.mean([auc([r['label'] for r in pred if r['category']==cat],[r['raw_logit'] for r in pred if r['category']==cat]) for cat in sorted({r['category'] for r in pred})]));return result
