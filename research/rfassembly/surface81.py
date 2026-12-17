"""Supplement to 81. Compare only training-bank surfaces with a matched camera.
No test set, no code paths from labels to ranking, no new auto-approval.
"""
from normal81 import reference_set,geom,compare
from decision81 import *
from lab81 import *
def index_bank(e):
    from collections import defaultdict
    bank=reference_set(e);index=defaultdict(list)
    # Use the same step and, at most, the two immediately following assemblies as local witnesses.
    # Keep 41 restricted to 40 only, as verified in the original manual audit.
    for _,entries in bank.items():
        for ref in entries:
            k=int(ref.stage[-2:])
            for j in ([40]if k==41 else range(max(1,k-2),k+1)):
                index['truck-%02d'%j].append(ref)
    return dict(index)
def local(s,rgb,idx):
    if s.stage not in idx or confidence34(s.pose)[0]<.84:return []
    g=model37(s.stage);p=geom(s.stage,s.pose,rgb);trials=[]
    for ref in idx[s.stage]:
        vals=compare(g,p,ref)
        if not vals:continue
        trials.append((vals[0]['cost']+.018*(s.stage!=ref.stage),-len(vals),ref.stage,vals))
    if not trials:return []
    # Use one camera throughout (prevents different exposures competing for best slot).
    rows=min(trials,key=lambda q:q[:2])[-1]
    return rows
def diagnose(z):
    assert z in ('train','dev')
    e=start()
    index=index_bank(e)
    for i,f in enumerate(fetch(z)):
        s=runone(e,f.hi,f.stage)
        q=local(s.s,f.hi,index)
        r=s.response
        strength=s.final['all']
        z1=[(x['slot'],x['ratio'],x['color'],x['texture'],x['intact'],x['rise'],x['cost'])for x in q]
        print(f.truth.step,f.truth.kind,r['status'],str(r['suggested'] or '-'),round(float(strength['pose'][0]),3),
              int(strength['number'][0,0]),round(float(strength['confidence'][0,0]),3),z1,flush=True)
if __name__=='__main__':diagnose(sys.argv[1])
