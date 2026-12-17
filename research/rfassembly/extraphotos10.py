"""Separate public captures for the two-alternative and guide-change tests. No credentials or archives saved."""
from acquire10 import URL,INDEX,T,ROWS,choose,path10,fetch10,ranges10,ThreadPoolExecutor
from source10 import *
import sys
PRIMARY=T
CHAINS=(('0770','0770_0013','0770_0013_0342'),('1447','1447_2471','1447_2471_2262'))
TWOGOALS=tuple(sorted(f'{a}_{b}'for a in ('1995','2492')for b in ('8721','8911','9282')))
def select_more():
    first=read09(PRIMARY/'requested.json')['frames']
    result={}
    for study in ['double','chain']:
        names=sorted(set(TWOGOALS)|{n for g in TWOGOALS for n in g.split('_')}) if study=='double' else sorted({n for seq in CHAINS for n in seq})
        choice={}
        for n in names:
            banned=set(seq_stems(n))|set(first.get(n,[]))
            free=sorted(Path(key).stem for key in ROWS if key.startswith('train/'+n+'/image/') and Path(key).stem not in banned)
            choice[n]=samples(free,7 if study=='double' else 14)
            assert not banned.intersection(choice[n])
        result[study]=choice
    assert not set(result['double']).intersection(result['chain'])
    assert sum(map(len,result['double'].values()))==77 and sum(map(len,result['chain'].values()))==84
    return result
def rows_for(study):
    plan=read09(PRIMARY/'extra/requested.json')[study]
    return [ROWS[f'train/{n}/{t}/{s}.{e}']for n,stems in sorted(plan.items()) for s in stems
            for t,e in [('image','jpg'),('pose','txt'),('intrinsic','txt'),('mask','png')]]
def fetch_more():
    plan=select_more()
    frozen_file(PRIMARY/'extra/requested.json',plan)
    rows=[r for g in plan for r in rows_for(g)]
    jobs=ranges10(rows)
    assert len(rows)==644
    print('files',len(rows),'bytes',sum(j[1]-j[0]+1 for j in jobs),'ranges',len(jobs),flush=True)
    if '--plan' in sys.argv:return
    with ThreadPoolExecutor(5) as workers:
        for i,n in enumerate(workers.map(fetch10,jobs)):
            if i%50==49:print('processed',i+1,flush=True)
    for group,photos in plan.items():
        # Files remain in the same project-only public photo cache. Only previously absent filenames were requested.
        hashes={path10(r).relative_to(PRIMARY).as_posix():sha09(path10(r))for r in rows_for(group)}
        assert not set(hashes)&set(read09(PRIMARY/'capture-lock.json')['files'])
        frozen_file(PRIMARY/group/'capture-lock.json',dict(files=hashes,source=sha09(PRIMARY/'extra/requested.json')))
        print(group,len(photos),len(hashes),flush=True)
if __name__=='__main__':fetch_more()
