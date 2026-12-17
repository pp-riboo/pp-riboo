"""Choose a single deployment candidate on 40 development products. Existing tests and personal photos are never read."""
from estimates35 import *
from policy34 import SELECT34,SCORES34,load_estimate34,branch34,summaries34,readcam33
from old34 import OLDLEDGER34
from aligned35 import gather_aligned35
PHASES35=['warm','course']
CHOICE35=S35/'choice.json'
RULESET35=dict(budget=PLAN34,arms=ARMS35,weight=.60,
  candidates='Two global controls. Each local arm alone, uncolored on the same camera (diagnostic), with palette support from other instances, and a fixed 60:40 average of the last with the refocused head. Use a local point when sampled. Bare local on a color-selected camera is a diagnostic only. Use nominal dev cuts per style.',
  objective='Choose color and uncolored independently by grouped cross validation merit using the v34 rule. Candidate order breaks ties in favor of a simpler existing method. No promotion or automated pass. The underlying v12 and v18 predictions are left untouched.')
def all_modes35(style):
    extra=['neighbor-'+k for k in ARMS35]+['bare-'+k for k in ARMS35]if style=='color'else []
    return ['previous','refocused']+ARMS35+['combined-'+k for k in ARMS35]+extra
def unite35(coarse,fine):
    # Coordinates use the same calibrated camera in both predictors. Fall back with a penalty if an instance is only one coarse pixel.
    a=coarse['score_vector'];b=fine['confidence']
    assert a.shape==b.shape
    use=b>=0.;older=a>=0.
    rate=RULESET35['weight']
    s=np.where(use,rate*b+(1.-rate)*np.maximum(a,0.),np.where(older,.68*a,-1.))
    # Resolve coordinates even for a part visible in the 192 grid but not sampled by a local crop.
    return s,use
def predictor35(z,i,style):
    data=read09(CTRL35)['results'][style]
    frozen=read09(SELECT34)['chosen'][style]
    previous=branch34(load_estimate34(z,i,style),frozen)
    case=aligned35(z,i,style)
    base=branch34(case,data['winner'])
    out={'previous':previous,'refocused':base}
    for name in ARMS35:
        phase,arm=name.split('-')
        fine=readlocal35(phase,z,i,style,arm)
        out[name]=basic35(fine)
        if style=='color':
            out['bare-'+name]=basic35(readlocal35(phase,z,i,style,'bare_'+arm))
            fine=readlocal35(phase,z,i,style,'neighbor_'+arm)
            out['neighbor-'+name]=basic35(fine)
        scores,use=unite35(base,fine)
        coords=[np.where(use,fine[k],case[k])for k in ['x','y']]
        out['combined-'+name]=nominate35(scores,*coords)
    return out
def table35(z,mode):
    assert z=='dev'or z=='next'and ALL35.is_file()
    rows={k:[]for k in all_modes35(mode)}
    for i in scenes35(z):
        pred=predictor35(z,i,mode)
        answers=targets32(z,i)
        for key,p in pred.items():rows[key].extend(describe34(z,i,p,answers))
    return rows
def choose_model35():
    confirm34();summary={};winners={}
    for style in ['color','plain']:
        table=table35('dev',style)
        result={name:proposal34(rows)for name,rows in table.items()}
        old=read09(SELECT34)
        assert result['previous']==old['outcomes'][style][old['chosen'][style]]
        previous=read09(CTRL35)['results'][style]
        assert result['refocused']==previous['entries'][previous['winner']]
        for name in ARMS35:
            phase,arm=name.split('-')
            original=fitlog35(phase)['selected'][arm]['result']['metrics'][style]
            q=result[name]
            assert original['merit']==q['merit']and original['cuts']==q['cuts']and original['outcomes']['ordinary']==q['development']['ordinary']['all']
        winners[style]=max((k for k in result if not k.startswith('bare-')),key=lambda k:result[k]['merit'])
        summary[style]=result
        for name,q in result.items():
            row=q['development']['ordinary']['all']
            print(style,name,q['merit'],[row[x] for x in ['slot_point','paired','fp','partial_correct','small_correct','without_cut']],flush=True)
    frozen_file(CHOICE35,dict(base=sha09(HOLD34),rule=RULESET35,choice=winners,data=summary,configuration=sha09(A/'choose35.py'),
        tables={phase:sha09(OUT35/phase/'dev.json')for phase in PHASES35},global_dev=sha09(PRED35/'dev.json'),automatic=False))
    print('chosen',winners,flush=True)
def setting35(style,level='ordinary',method=None):
    menu=read09(CHOICE35)
    if method is None:method=menu['choice'][style]
    return method,menu['data'][style][method]['cuts'][level]
def selected_protocol35():
    confirm34()
    c=read09(CHOICE35)
    assert c['configuration']==sha09(A/'choose35.py')and c['rule']==RULESET35 and not c['automatic']
    assert c['global_dev']==sha09(PRED35/'dev.json')
    for phase in PHASES35:
        assert read09(OUT35/phase/'configuration.json')==forecast_rules35(phase)
        assert c['tables'][phase]==sha09(OUT35/phase/'dev.json')
    return dict(choices=sha09(CHOICE35),basis=sha09(HOLD34),lens=sha09(RECIPE35),peeling=sha09(PEELTEST35),
        grade=codes24('choose35 estimates35 judge35 history35 policy34 judge34 historical34'),windows=sha09(RECORD35),
        note='Before opening any new evaluation masks. Never trained or calibrated on personal images. History is a repeated audit only. Descriptive research. No release.')
def verify_selected35():
    assert selected_protocol35()==read09(SEAL35)
def seal35():
    assert not (S32/'held-out-predictions.json').exists()
    frozen_file(SEAL35,selected_protocol35())
    verify_selected35()
    print('held-out prediction methods fixed',flush=True)
def certify35():
    verify_selected35()
    assert not (S32/'held-out-predictions.json').exists()
    for z in ['next','history']:
        for i in scenes35(z):
            for style in kinds34(z,i):
                p=predictor35(z,i,style)
                assert len(p)==len(all_modes35(style))
                views=read09(paths35(z,i).with_suffix('.json'))['images']
                assert views==read09(folders34(z,i,style).with_suffix('.json'))['images']
                n=len(p['previous']['number'])
                for k,item in p.items():
                    assert item['number'].shape==(n,2)
                    assert np.isfinite(item['confidence']).all()
                    assert ((item['x']>=0)&(item['x']<384)&(item['y']>=0)&(item['y']<384)).all()
    proof={z:{name:sha09(directory/(z+'.json'))for name,directory in [('initial',SCORES34),('local',PRED35)]+[(k,OUT35/k)for k in PHASES35]}for z in ['next','history']}
    frozen_file(ALL35,dict(methods=sha09(SEAL35),cohorts=proof,also=sha09(OLDLEDGER34)))
    print('forecasts certified',flush=True)
if __name__=='__main__':
    for x in sys.argv[1:]:
        if x=='choose':choose_model35()
        elif x=='seal':seal35()
        elif x=='verify':verify_selected35()
        elif x=='certify':certify35()
        else:raise ValueError('unknown condition')
