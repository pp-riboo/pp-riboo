"""Verify immutability and aggregate paired results without touching captured images."""
import json,hashlib,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
A=Path(__file__).resolve().parent
P=A/'private'
ROOT=P/'v89'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p):return json.loads(p.read_bytes())
def confirm():
    reg=rd(ROOT/'rules.json');cfg=ROOT/'offline/recipe.json';recipe=rd(cfg)
    decisions=ROOT/'offline/decision.json';decision=rd(decisions)
    pre=ROOT/'independent-protocol.json';test=rd(ROOT/'independent-report.json')
    assert decision['recipe']==digest(cfg)and recipe['config']==digest(ROOT/'rules.json')
    assert test['protocol']==digest(pre) and rd(pre)['lock']==digest(decisions)
    assert recipe['cuda'] and test['selection']==decision['candidate']=='baseline'
    assert decision['apk_changed']==test['apk_changed']==False
    assert digest(P/'v84/android/Selected86.bytes')==reg['baseline']
    assert digest(P/'v84/android/Mask84.bytes')==reg['camera']
    assert digest(P/'v84/phone-locked.json')==reg['locked']
    assert digest(ROOT/'frames/protocol.json')==reg['group_protocol']
    for k in ['train','dev']:
        index=ROOT/'frames'/k/'ready.json'
        assert digest(index)==recipe['banks'][k]
        for name,h in rd(index)['entries'].items():assert digest(index.parent/(name+'.npz'))==h
    for arm,data in decision['arms'].items():
        assert digest(ROOT/'offline'/(arm+'.bytes'))==data['engine']
        if arm!='baseline':
            assert not data['gates']['pass_all'] and [row['seed']for row in data['endpoints']]==reg['seeds']
            for row in data['endpoints']:
                target=ROOT/'offline'/(arm+'-'+str(row['seed'])+'.safetensors')
                assert row['updates']==reg['updates'] and row['delta_L2']>0 and row['checkpoint']==digest(target)
    totals=defaultdict(Counter);paired=defaultdict(Counter);delta=[]
    assert sorted(test['data'])==sorted(reg['blind'])
    for kit,sig in sorted(test['data'].items()):
        path=ROOT/'fixed'/(kit+'.json');assert digest(path)==sig
        d=rd(path);assert d['protocol']==digest(pre)
        assert d['pairs']+d['skip']==len(reg['blind'][kit])*len(reg['blind_views'])
        for k,r in d['counts'].items():totals[k].update(r)
        for k,r in d['paired'].items():paired[k].update(r)
        a,b=(d['counts'][q+'/all']for q in ['baseline','twins'])
        delta.append([a['n']]+[b[k]-a[k]for k in ['hit','quiet','wrong','after_match']])
    assert dict(totals)==test['aggregate']and dict(paired)==test['paired']
    for key,m in totals.items():
        assert m['n']==m['fp']+m['normal_hold']+m['normal_quiet']==m['hit']+m['wrong']+m['quiet']+m['hold']
        assert m['n']==sum(t for k,t in m.items()if k.startswith('cause_'))
        assert m['hit']==m['cause_hit']>=m['after_match']>=m['after_full']
    # Descriptive sensitivity to re-sampling product clusters, never used for selection.
    sample=np.array(delta)
    idx=np.random.default_rng(8911902).integers(0,len(sample),(20000,len(sample)))
    s=sample[idx].sum(1)
    ci=np.percentile(s[:,1:]/s[:,0,None]*100,[2.5,97.5],axis=0).round(2).T.tolist()
    print('CUDA updates',sum(len(d.get('endpoints',[]))*reg['updates'] for d in decision['arms'].values()),'candidate',decision['candidate'])
    print('product wins / ties / losses',*[int((np.sign(sample[:,1])==s).sum())for s in [1,0,-1]])
    print('resample products, paired delta pp',dict(zip(('hit','quiet','wrong','after_match'),ci)))
    for k in ['baseline','control','twins']:
        a=totals[k+'/all'];print(k,'pairs, strict, wrong, quiet, hold, FP, corrected',*[a[n]for n in ('n','hit','wrong','quiet','hold','fp','after_match')])
    assert len(test['data'])==16 and totals['baseline/all']['n']==450 and test['skipped']==0
if __name__=='__main__':
    if not __debug__:sys.exit('Assertions required.')
    confirm()
