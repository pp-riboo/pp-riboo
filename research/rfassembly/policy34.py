"""Pick a profile only on the fully predicted cameras from the development CAD products. Keep operational decisions provisional."""
from forecast34 import *
from evidence33 import cut33
from draw32 import history32
PLAN34=dict(ordinary=.05,cautious=.02,select='Among learned responses only. Four-fold product grouped development estimates of correct slot and point, normal false alarms, early partial target accuracy and pair order. Max center at .05 normal budget. Same method for both cuts. Fixed selection separately for nominal color and plain geometry.',
   target='One omitted part. Observable >=24 pixels in unoccluded nominal slot, at least 10 pixels with RGB delta >=8 in 384-pixel square. A correct pixel and a correct slot must occur together. No credit for predicting the right answer when the two inputs are identical.',
   controls='Report all predictions, including invisible pairs, small and partial. Do not infer assembly approval from missing negative evidence. The final threshold is computed on all nominal development renderings only. Real photo calibration remains unverified.')
def eligible34(row):
    return row['observable']
def describe34(z,i,p,d):
    # The predictor saw random image order. Restore pair membership only once the estimates have been saved.
    rows=[];order=np.argsort(d.order)
    assert len(p['confidence'])==len(order)
    ids=reserve25()[z][i]['part']
    for j,q in enumerate(d.rows):
        a,b=order[2*j:2*j+2]
        s=p['confidence'];c=p['number']
        m=d.missing[j];v=q['number']
        assert v<=len(ids)
        hit=m[p['y'][b],p['x'][b]]&(c[b]>0)
        correct=c[b]==v;both=hit&correct
        first=c[b,0];duplicate=sum(1 for x in ids if x['design']==q['label'])>1
        named=first>0 and ids[first-1]['design']==q['label']
        rows.append(dict(product=int(i),case=j,mode=q['mode'],visible=eligible34(q),pixels=q['pixels'],small=q['small'],partial=q['partial'],
             repeated=bool(duplicate),same=q['hidden'],clean=float(s[a,0]),error=float(s[b,0]),
             second=float(s[b,1]),correct=bool(both[0]),any_first=bool(correct[0]),point=bool(hit[0]),
             top2=bool(both[1]),design=bool(named),available=bool(p['available'][b]),
             equal=bool(np.array_equal(c[a],c[b])and np.allclose(s[a],s[b],rtol=.0,atol=.005))))
    return rows
def profile34(rows,cut):
    pool=[r for r in rows if r['visible']]
    def count(body,group=pool):return sum(bool(body(r))for r in group)
    def criterion(r):return r['error']>=cut and r['correct']
    def pair(r):return criterion(r)and r['clean']<cut
    def less(r):return r['small']
    return dict(n=len(rows),visible=len(pool),positive=count(lambda r:r['error']>=cut),
          fp=count(lambda r:r['clean']>=cut,rows),point=count(lambda r:r['error']>=cut and r['point']),
          slot=count(lambda r:r['error']>=cut and r['any_first']),design=count(lambda r:r['error']>=cut and r['design']),
          slot_point=count(criterion),paired=count(pair),without_cut=count(lambda r:r['correct']),
          top_two=count(lambda r:criterion(r)or r['second']>=cut and r['top2']),
          available=count(lambda r:r['available']),ordered=count(lambda r:r['error']>r['clean']),
          partial=count(lambda r:r['partial']),partial_correct=count(lambda r:r['partial']and criterion(r)),
          small=count(less),small_correct=count(lambda r:less(r)and criterion(r)),
          repeated=count(lambda r:r['repeated']),repeated_correct=count(lambda r:r['repeated']and criterion(r)),
          hidden=count(lambda r:r['same'],rows),hidden_alert=count(lambda r:r['same']and r['error']>=cut,rows),
          hidden_diverged=count(lambda r:r['same']and (r['error']>=cut)!=(r['clean']>=cut),rows),
          identical_disagreement=count(lambda r:r['same']and not r['equal'],rows))
def aggregate34(rows,cut):
    groups={'all':rows}
    for k in sorted({r['mode']for r in rows}):groups[k]=[r for r in rows if r['mode']==k]
    return {k:profile34(v,cut)for k,v in groups.items()}
def recal34(rows,budget):
    return cut33([q['clean']for q in rows],budget)
def proposal34(rows):
    grouped=[]
    for fold in range(4):
        ref=[q for q in rows if q['product']%4!=fold];check=[q for q in rows if q['product']%4==fold]
        threshold=recal34(ref,PLAN34['ordinary'])
        grouped.append(profile34(check,threshold))
    output=dict(sum([Counter(x)for x in grouped],Counter()))
    def score(k):return output.get(k,0)
    criterion=(.47*score('slot_point')+.20*score('paired')+.08*score('ordered')+.05*score('without_cut'))/max(1,score('visible'))
    criterion+=.10*score('partial_correct')/max(1,score('partial'))+.10*score('small_correct')/max(1,score('small'))-.8*score('fp')/score('n')
    cuts={k:recal34(rows,PLAN34[k])for k in ['ordinary','cautious']}
    return dict(cuts=cuts,cv=output,merit=round(criterion,7),development={k:aggregate34(rows,v)for k,v in cuts.items()})
def summaries34(z,mode):
    result={k:[]for k in TAGS34}
    for i in lesson34(z):
        p=load_estimate34(z,i,mode)
        d=targets32(z,i)
        for how in TAGS34:result[how].extend(describe34(z,i,branch34(p,how),d))
    return result
def choose34():
    assert read09(SHEET34)==pipeline34()
    report={};winning={}
    for style in ('color','plain'):
        data=summaries34('dev',style)
        plans={k:proposal34(rows)for k,rows in data.items()}
        best=max(TAGS34[1:],key=lambda k:plans[k]['merit'])
        winning[style]=best
        report[style]=plans
        for k,q in plans.items():
            m=q['development']['ordinary']['all']
            print(style,k,q['merit'],[m[name]for name in ['n','visible','slot_point','without_cut','fp','small_correct','partial_correct','hidden_alert','hidden_diverged']],q['cuts'],flush=True)
    frozen_file(SELECT34,dict(model=sha09(SHEET34),data=sha09(SCORES34/'dev.json'),rule=PLAN34,chosen=winning,outcomes=report,version=sha09(A/'policy34.py'),approval=False))
    print('development winners',winning,flush=True)
def audit_policy34():
    p=read09(SELECT34)
    assert p['version']==sha09(A/'policy34.py')and p['model']==sha09(SHEET34)and p['data']==sha09(SCORES34/'dev.json')
    assert not p['approval']and p['rule']==PLAN34 and read09(SHEET34)==pipeline34()
    return dict(choices=sha09(SELECT34),decision=sha09(FINAL33),targets=sha09(BOOK32),cut_table=PLAN34,
        experiment='v18 both heads and v33 comparison, same images. 44 unseen + 12 earlier CAD products separated; real observations as historical diagnostics. No replacement of public apps, no automatic pass.',
        layers=codes24('policy34 forecast34 views34 historical34 old34 judge34 geometry29 compare33 evidence33 fit33 maps33 cameras33 pose32 draw32 realgrade12 physical18'))
def confirm34():
    assert read09(HOLD34)==audit_policy34()
def seal34():
    frozen_file(HOLD34,audit_policy34())
    confirm34()
    frozen_file(S32/'allow-held-out.json',dict(freeze=sha09(HOLD34),input=sha09(BOOK32)))
    print('comparison locked before evaluation',flush=True)
def setting34(style,level,method=None):
    p=read09(SELECT34)
    if method is None:method=p['chosen'][style]
    return method,p['outcomes'][style][method]['cuts'][level]
if __name__=='__main__':
    for x in sys.argv[1:]:
        if x=='select':choose34()
        elif x=='lock':seal34()
        elif x=='verify':confirm34()
        else:raise ValueError('unknown operation')
