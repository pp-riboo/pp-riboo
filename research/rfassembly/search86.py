"""Blind ranking by foreground shape + color, optionally verify top matches with the real mesh."""
from test86 import *
def searchdev():
    init82();e=Camera86('move86')
    decks={k:atlas84(k)for k in stages84()if k.startswith(('truck','helicopter'))}
    start=time.time();items=[]
    fake=[(k,y[0],False)for k,j,y in inputs84('dev') if j%2==0]
    real=[(a.stage,a.hi,True)for a in fetch('dev',labels=False)]
    from concurrent.futures import ThreadPoolExecutor
    def run(param):
        a,k,img,physical=param
        if not hasattr(LOCAL,'dev'):LOCAL.dev=Camera86('move86')
        o=LOCAL.dev
        ranking=o.identify(k,img,decks)
        refined=[]
        for s,coarse,shape,col in ranking[:8]:
            p=o.photo(s,img).p
            refined.append((s,coarse,float(p[13]),float(p[15])))
        return dict(example=a,stage=k,physical=physical,order=ranking,details=refined)
    with ThreadPoolExecutor(2) as ex:
        for row in ex.map(run,[(i,*a)for i,a in enumerate(real+fake)]):
            items.append(row)
            if len(items)%10==0:print(len(items),'seconds',round(time.time()-start,2))
    json84(Q/'step-search-dev.json',dict(items=items))
    analyze()
def analyze():
    records=rd(Q/'step-search-dev.json')['items']
    for kind in [True,False]:
        r=[q for q in records if q['physical']==kind];print('real',kind,'examples',len(r))
        for mode in ['basic','mesh','blend']:
            rank=[]
            for q in r:
                first=[t[0]for t in q['order']]
                if mode!='basic':
                    fn=(lambda v:v[2])if mode=='mesh'else (lambda v:.8*v[2]+.2*v[1])
                    first=[t[0]for t in sorted(q['details'],key=fn,reverse=True)]+first[8:]
                rank.append(first.index(q['stage'])if q['stage']in first else 999)
            print(mode,[(i,sum(a<i for a in rank))for i in [1,3,5,8]],flush=True)
if __name__=='__main__':searchdev()
