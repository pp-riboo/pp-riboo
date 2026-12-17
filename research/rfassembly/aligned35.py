"""Controlled experiment. Same v33 weights, substitute only the top camera with a fitted focal length."""
from forecast34 import *
from refocus35 import *
from policy34 import describe34,proposal34
PRED35=S35/'counterpart'
PROTOCOL35=PRED35/'setup.json'
CTRL35=PRED35/'dev-choice.json'
def rule_align35():
    assert read09(SHEET34)==pipeline34()and read09(RECIPE35)==focus_rule35()
    return dict(changes='Hold fixed the model and competing pose priors. Re-render top reference with continuously optimized focal length. Compare with unmodified v34. Select only on development images.',
              dev=sha09(MEASURE_FOCUS35),module=codes24('aligned35 refocus35 forecast34 fit33 views34'),weights=sha09(SHEET34),cameras=sha09(RECIPE35))
MEASURE_FOCUS35=FOCUS35/'validation.json'
def revise35(g,q,new,style):
    assert np.array_equal(q['original'][:,0],new['primary'])
    for k in ['t','rot','focal']:
        q[k][:,0]=new[k]
    for j in range(len(q['features'])):
        feat=fields33(g,new['rot'][j],new['t'][j],new['focal'][j])
        if style=='plain':feat[:,:,3:6]=0
        q['features'][j,0]=feat
    return q
def patha35(z,i,style):
    return PRED35/z/(str(i)+'-'+style+'.npz')
def compute_aligned35(z):
    if z in ('next','history'):assert (S35/'published.json').is_file()
    deterministic33();seed25(SEED29)
    frozen_file(PROTOCOL35,rule_align35())
    model,head=load33()
    digest=sha09(FOCUS35/(z+'.json'))
    tic=perf_counter()
    ledger={}
    for j,i in enumerate(lesson34(z)):
        g=sourcecase34(z,i)
        entries={}
        for style in kinds34(z,i):
            p=patha35(z,i,style);info=p.with_suffix('.json')
            if not info.exists():
                im,q=pull34(z,i,style)
                new=refocused35(z,i,style)
                prepared=revise35(g,q,new,style)
                data=predict34(g,im,prepared,style,model,head)
                out=save30(p,data,S35)
                frozen_file(info,dict(views=digest,protocol=sha09(PROTOCOL35),hash=out,exposures=len(im)))
            record=read09(info)
            assert record['protocol']==sha09(PROTOCOL35)and record['views']==digest and sha09(p)==record['hash']
            entries[style]=sha09(info)
        ledger[str(i)]=entries
        if j==0 or (j+1)%10==0:print('aligned',z,j+1,len(lesson34(z)),int(perf_counter()-tic),'s',flush=True)
    frozen_file(PRED35/(z+'.json'),dict(signature=sha09(PROTOCOL35),results=ledger))
def aligned35(z,i,style):
    card=read09(PRED35/(z+'.json'))
    f=patha35(z,i,style);m=f.with_suffix('.json')
    assert card['signature']==sha09(PROTOCOL35)and card['results'][str(i)][style]==sha09(m)
    return load30(f,read09(m)['hash'])
def gather_aligned35(z,mode):
    if z=='next':assert (S35/'all-predictions.json').is_file()
    table={k:[]for k in TAGS34}
    for i in lesson34(z):
        p=aligned35(z,i,mode)
        d=targets32(z,i)
        for method in TAGS34:
            table[method].extend(describe34(z,i,branch34(p,method),d))
    return table
def analyze35():
    records={}
    for mode in ['color','plain']:
        trial=gather_aligned35('dev',mode)
        results={name:proposal34(rows)for name,rows in trial.items()}
        win=max(TAGS34[1:],key=lambda m:results[m]['merit'])
        records[mode]=dict(winner=win,entries=results)
        for name,v in results.items():
            t=v['development']['ordinary']['all']
            print(mode,name,v['merit'],[t[k]for k in ['slot_point','fp','small_correct','partial_correct','paired','without_cut']],v['cuts']['ordinary'],flush=True)
    frozen_file(CTRL35,dict(registry=sha09(PRED35/'dev.json'),results=records,code=codes24('aligned35 policy34')))
if __name__=='__main__':
    for x in sys.argv[1:]:
        if x=='analyze':analyze35()
        else:compute_aligned35(x)
