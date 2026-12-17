"""Local PDF-to-element lookup. No training labels, product images or catalogue answers in the matcher."""
from source10 import *
from pathlib import Path
import base64,sys,subprocess
HOME19=P/'v19'
ASSET19=R.parent/'assets/guides/truck31146'
MAIN19='6497655'
BACK19='6497657'
BASIS19=HOME19/'base.json'
RETRIEVED19=HOME19/'retrieval.json'
STAGE19=HOME19/'guide.json'
BASELINK19='https://www.lego.com/cdn/product-assets/product.bi.core.pdf/'
def fixed19():
    return dict(inputs={k:sha09(ASSET19/'sources'/(k+'.pdf'))for k in [MAIN19,BACK19]},processors={s:sha09(A/s)for s in ('boxes19.py','inventory19.py')},
        scope='First official build of 31146. Only callout and inventory icons. Retrieval has no category labels, order prior, manual edit or inventory-balancing assignment. Independent nearest icon. Duplicate item numbers and repeated subassemblies count only once per callout. No approval or photo training.',
        holdout='Audit pre-existing reviewed step lists for six designs only after committing all PDF predictions. Quantities compared to inventory after matching. No claim for unfamiliar page styles.')
def flatten19(d):
    return [dict(page=int(k),**z)for k,v in d.items()for z in v['items']]
def raw19():
    worker=A/'boxes19.py'
    assert worker.is_file()and worker.resolve().parent==A.resolve()
    r=subprocess.run([sys._base_executable,'-X','utf8','-B',str(worker),MAIN19,BACK19],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=120)
    if r.returncode:raise RuntimeError('pypdfium2 and Pillow required in the base runtime')
    a,b=[json.loads(d)for d in r.stdout.splitlines()]
    rows,inv=flatten19(a),flatten19(b)
    for r in rows+inv:
        x,y,u,v=r['label'];k,h,_,_=r['region']
        assert abs(k-x)<3 and abs(h-v)<4
        assert r['number']>0
    for r in inv:
        ids=set(r['elements'])
        assert len(ids)==1
        r['element']=next(iter(ids))
    assert len(set(r['element']for r in inv))==len(inv)
    for r in rows:assert len(r['candidates'])==1
    return a,b,rows,inv
def thumb19(r):
    return cv2.imdecode(np.frombuffer(base64.b64decode(r['icon'],validate=True),'u1'),1)
def span19(r):
    x,y,u,v=r['region']
    return np.array([u-x,v-y],np.float32)
def descriptor19(r,catalog):
    rgb=thumb19(r)[:,:,::-1].astype('f')
    bg=np.array([212,237,252]if catalog else[178,215,243],'f')
    blue=np.abs(rgb-bg).max(2)
    frac=((blue-8.)/32.).clip(0.,1.)
    painted=rgb*frac[:,:,None]+(1.-frac[:,:,None])*182.
    rgb=cv2.resize(painted,(28,28),interpolation=cv2.INTER_AREA)/255.
    c=cv2.resize(frac,(28,28),interpolation=cv2.INTER_AREA)
    v=rgb.mean(2)
    edges=np.stack([cv2.Sobel(v,cv2.CV_32F,k,1-k)*.25 for k in (1,0)],2)
    shape=span19(r)/(.75 if catalog else 1.)
    return rgb,c,edges,shape
def compare19(rows,inv):
    def pack(v):return [np.stack(q)for q in zip(*v)]
    specs=[descriptor19(a,False)for a in rows]
    atlas=pack([descriptor19(b,True)for b in inv])
    costs=[]
    for rgb,mask,edge,s in specs:
        color=np.abs(rgb-atlas[0]).mean((1,2,3))
        gap=np.abs(mask-atlas[1]).mean((1,2))
        structure=np.abs(edge-atlas[2]).mean((1,2,3))
        scale=np.abs(np.log(s/atlas[3])).sum(1)
        costs.append(color+.12*gap+.31*structure+.29*scale)
    return np.stack(costs)
def link19(book,page):
    assert book in (MAIN19,BACK19)and 0<page<80
    return BASELINK19+book+'.pdf#page='+str(page)
def getsteps19(a):
    # A component is a consecutive run whose printed instruction numbers start at one.
    section=-1;last=0;units={};keys={}
    for pg,p in a.items():
        for num,rect in sorted(p['head']):
            if num==1:section+=1;last=0
            assert num==last+1
            last=num
            tag=['truck','helicopter'][section]+'-'+f'{num:02d}'
            units[tag]=dict(section=section,step=num,page=int(pg),source=link19(MAIN19,int(pg)),parts=[])
            keys[(int(pg),num)]=tag
    for pg,p in a.items():
        if p['head']:continue
        prior=[k for k,v in units.items()if v['page']==int(pg)-1]
        assert prior
        units[prior[-1]].setdefault('continuations',[]).append(int(pg))
    assert len(units)==96
    return units,keys
def solve19(a,rows,inv):
    units,keys=getsteps19(a)
    matrix=compare19(rows,inv)
    assert np.isfinite(matrix).all()
    for i,r in enumerate(rows):
        pg=r['page'];key=keys[(pg,r['candidates'][0])]
        ii=np.argsort(matrix[i])[:3]
        scores=matrix[i][ii]
        nearest=inv[ii[0]]
        units[key]['parts'].append(dict(qty=r['number'],element=nearest['element'],inventory_page=nearest['page'],region=r['region'],
            score=round(float(scores[0]),6),alternatives=[inv[j]['element']for j in ii[1:]],margin=round(float(scores[1]-scores[0]),6)))
    for u in units.values():u['parts'].sort(key=lambda r:(-round(r['region'][1]/5),r['region'][0]))
    catalog={r['element']:dict(qty=r['number'],page=r['page'],region=r['region'])for r in inv}
    return dict(config=fixed19(),source='31146',steps=units,inventory=catalog,approval=False)
def check19():
    result=read09(RETRIEVED19)
    assert result['config']==fixed19()and not result['approval']
    return result
def compare_count19(guide):
    predicted=Counter()
    for v in guide['steps'].values():
        for row in v['parts']:predicted[row['element']]+=row['qty']
    ref=Counter({k:v['qty']for k,v in guide['inventory'].items()})
    return dict(extra=dict(predicted-ref),missing=dict(ref-predicted),matched=sum((predicted&ref).values()),total=sum(ref.values()))
def run19():
    a,b,rows,inv=raw19()
    guide=solve19(a,rows,inv)
    summary=compare_count19(guide)
    print('steps',len(guide['steps']),'calls',len(rows),'inventory',len(inv),'count',summary,flush=True)
    print('no new part',[k for k,v in guide['steps'].items()if not v['parts']])
    print('uncertain',sorted((round(p['margin'],4),k,p['element'],p['alternatives'][0],p['score'])for k,v in guide['steps'].items()for p in v['parts'])[:5])
    if '--freeze'in sys.argv:
        frozen_file(RETRIEVED19,guide)
        assert check19()==guide
        print('frozen',sha09(RETRIEVED19))
if __name__=='__main__':run19()
