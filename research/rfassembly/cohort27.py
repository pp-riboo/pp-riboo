"""Check repeated product numbers in older research. Held-out products are not the same as never previously evaluated products."""
from render25 import *
from pathlib import Path
ROOT27=P/'v27'/'cad'
HISTORY27=P/'v18'/'novel.json'
PROTO27=ROOT27/'product-audit.json'
def product27(row):
    return row['set'].split('-')[0]
def cohort27():
    d=reserve25()
    q=read09(HISTORY27)['rows']
    history=set(product27(r)for r in q)
    verify=set(r['geometry']for r in q)
    pid={};geom={};info={}
    for role,rows in d.items():
        pid[role]=set(map(product27,rows))
        geom[role]=set(r['geometry']for r in rows)
        current=[i for i,b in enumerate(rows)if product27(b)in history or b['geometry']in verify]
        info[role]=dict(count=len(rows),product_overlap=len(pid[role]&history),geometry_overlap=len(geom[role]&verify),seen18=current,
            other=[i for i,b in enumerate(rows)if i not in current])
    for z in ('audit','next'):
        for y in d:
            if z!=y:assert not (pid[y]&pid[z] or geom[y]&geom[z])
    assert len(info['audit']['other'])==44 and len(info['next']['other'])==44
    return dict(method=sha09(A/'cohort27.py'),source=sha09(EXTRA25),old=sha09(HISTORY27),roles=info,
          rationale='Unlike training separation, a first-time evaluation needs exclusion of prior test product IDs and layouts. Never compare v25+ on the old v18 omission cohort as independent. Do not use v18 held-out answers in training. Keep the 12 historical in each reserved group separate.',
          denominator='Report 44 fresh families separately from 12 historic. The next group remains unused until a distinct protocol is fixed. A new arrangement from the same product does not count as a new product.')
def group27(z,i):
    d=read09(PROTO27)
    assert d['source']==sha09(EXTRA25)and z in ('audit','next')
    return 'earlier'if i in d['roles'][z]['seen18']else 'fresh'
def start27():
    frozen_file(PROTO27,cohort27())
    print({z:[v['count'],v['product_overlap'],v['geometry_overlap'],len(v['other'])]for z,v in read09(PROTO27)['roles'].items()},flush=True)
if __name__=='__main__':start27()
