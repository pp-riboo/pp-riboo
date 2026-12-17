"""Separate, versioned user-visible review policy. The sealed decision81 benchmarks are unchanged."""
from stability81 import *
from guide41 import track41
def verified_reports():
    config=rd(ST/'plan.json');seal=filehash(ST/'plan.json')
    assert config['code']==src('stability81','witness81','normal81','surface81','controls81')
    assert config['perturb']==filehash(WIT/'perturbed.json')and config['verified']==filehash(WIT/'internal.json')
    a=rd(ST/'internal.json');b=rd(ST/'simulation.json')
    assert a['plan']==b['plan']==seal
    p=a['comparison']
    for split in ['train','dev']:
        now=p[split]['stable'];base=p[split]['base']
        assert now['roi']>=base['roi']and now['normal_mark']<=base['normal_mark']and now['outside']<=base['outside']
    assert p['perturbed']['stable']['normal_mark']==0
    assert b['stats']['intact_after']<=b['stats']['intact_before']
    return dict(study=seal,controlled=filehash(ST/'internal.json'),renders=filehash(ST/'simulation.json'),
             code=src('advisory81','device81','serve81'),settings='Local reference comparison and conservative re-photograph route for the manually confirmed USB preview. Fewer confident signals on synthetic single-surface changes must be reported. No automatic pass.',automatic=False)
def transport():
    cfg=verified_reports()
    original=rd(ST/'qualified.json')
    assert {k:v for k,v in cfg.items() if k!='code'}=={k:v for k,v in original.items() if k!='code'}
    assert original['code']['serve81']==cfg['code']['serve81']
    for name in ['device81','advisory81']:
        assert filehash(V/'archive'/('sealed-'+name+'.txt'))==original['code'][name]
    return dict(approval=cfg,prior=filehash(ST/'qualified.json'),
        change='Transport-only fix after a converted mechanical shape resulted in an unsupported proxy error. New response directs the user to manual comparison. No changes to score, model, training or thresholds.',automatic=False)
def checked():
    cfg=rd(ST/'transport.json')
    if cfg!=transport():raise ValueError('unverified evidence path')
    return cfg
def ready(e):
    checked()
    bank=index_bank(e)
    if not bank:raise ValueError('missing reference evidence')
    return bank
def process(e,y,rgb,previous='',require_reference=False):
    if require_reference and not previous:raise ValueError('evidence without previous location')
    row,_=stable(e,y,rgb,e.bank,previous)
    if require_reference and row['tracked'] and row['tracked']['status']=='BELOW_THRESHOLD' and not row['suggested']:
        stage=y.s.stage
        n=registry47()[stage]['slots'].index(previous)+1
        rows=local(y.s,rgb,e.bank)
        # A reference-only concern cannot silently clear just because the reference is no longer visible.
        intact=next((x for x in rows if x['slot']==n),None)
        if (not intact or n in witness(rows) or intact['ratio']>=1.4 or intact['color']>=.075 or not row['alignment']):
            row['tracked'].update(status='NOT_VISIBLE',point=None)
            row.update(status='RETAKE',basis='no_reference',alert=True)
    return row
if __name__=='__main__':
    freeze(ST/'transport.json',transport())
    checked()
    print('local, manual-only review policy qualified',flush=True)
