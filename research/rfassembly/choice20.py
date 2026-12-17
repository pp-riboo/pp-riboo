"""Select a checkpoint only on the two registration tasks. Protect the transfer comparison from photo feedback."""
from fit20 import *
ARM20=S20/'learning.json'
def recipes20():
    a=read09(FAMILY20/'raw.json')
    assert a['code']==sha09(A/'match20.py') and a['data']==sha09(SOURCES20)
    out=dict(raw=a['record']);runs={};manifests=[];initial=[];hashes={}
    for method in MODES20:
        results=read09(FAMILY20/method/'run.json')
        assert sha09(FAMILY20/method/'run.json')
        choice=bundle20(method)
        out[method]=choice['dev']
        assert len(results['rounds'])==RECIPE20['epochs']
        initfile=results['init'];initial.append(initfile)
        runs[method]=dict(sha=sha09(FAMILY20/method/'run.json'),epoch=choice['epoch'],selected=choice['sha'],
             total_updates=results['total_updates'],retained=choice['total_steps'])
        data=[]
        for record in results['rounds']:
            assert record==bundle20(method,record['epoch'])
            assert record['inputs']['unique']==70086 and record['inputs']['steps']==2191
            data.append(record['inputs'])
            if method=='joint':
                assert record['changed']['dino']['updated']==56 and record['changed']['projection']['updated']==26
            else:assert 'dino'not in record['changed']and 'projection'not in record['changed']
        manifests.append(data)
    assert manifests[0]==manifests[1]and initial[0]==initial[1]
    decision=max(MODES20,key=lambda k:out[k]['selection'])
    # Supplement added after the first arm's development run, before opening any test inputs.
    # The original prescribed utility still makes the checkpoint and trunk choice.
    a=out[decision]['fixed'];b=out[decision]['other']
    def dominates(d,method):
        return all(d['value'][k]>=d[method][k]for k in ('top1','macro1','top3'))
    same_readout=dominates(a,'known')and dominates(b,'match')
    readout=dict(fixed='value'if same_readout else'known',other='value'if same_readout else'match',
        explanation='Secondary development-only simplification after frozen arm. Use the same descriptor alone if it does not reduce top-1, macro top-1, or top-3 in either task. Present all original results. No test feedback.')
    return dict(origin=policy20(),matches=manifests[0],same_initial=initial[0],selected=decision,dev=out,history=runs,
        script=sha09(A/'choice20.py'),readout=readout,plan='A single candidate from two equal training schedules selected by fixed development objective. Camera selection and part identity are separate tasks. No application change.')
@lru_cache(1)
def selection20():
    m=read09(ARM20)
    assert m==recipes20()
    return m
def initialize20():
    assert not FREEZE20.exists()
    z=recipes20()
    frozen_file(ARM20,z)
    print('choice',selection20()['selected'])
    for name,record in z['dev'].items():print(name,line20(record,name!='raw'))
if __name__=='__main__':initialize20()
