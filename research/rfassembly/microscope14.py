"""A nested, CC BY-SA 4.0 LDraw project. Identify every placement by the printed module and page it came from."""
from scopeget14 import MIC14,A14,REV14,TARGET14,bytes14
from omrshape10 import mesh_of,transform_ok,signature,library,local
from source10 import read09,frozen_file,sha09
from collections import Counter
from functools import lru_cache
import numpy as np,re
M14=MIC14.parent
OLD14=A14.parent/'manual_real_v57'
MODULE14={
    'mikroskop.ldr':('microscope',[*range(1,10),11,12,13,14,27,*range(41,54),69]),
    'top_part_ocular.ldr':('ocular',list(range(54,69))),
    'led.ldr':('LED',[10]),
    'moving_part.ldr':('moving carrier',list(range(23,26))),
    'distance_adjust.ldr':('focus adjuster',[*range(15,23),26]),
    'objective high-m.ldr':('high-power objective',list(range(35,41))),
    'objective low-m.ldr':('low-power objective',list(range(28,35)))}
CREDIT14=dict(title='LegoMicroscope',upstream='https://github.com/tobetz/LegoMicroscope/tree/'+REV14,
             license='https://creativecommons.org/licenses/by-sa/4.0/',
             attribution='Bart E. Vos, Emil Betz Blesa, Timo Betz and project contributors',
             changes='Recomputed transformed placements and publication pages. Real build photographs used for separate evaluation. No distribution or training.')
@lru_cache(1)
def parse14():
    blocks={};stack=[];module=None
    source=bytes14('structure.ldr').decode('latin1')
    def flush():
        if stack:
            assert module in MODULE14
            blocks[module].append(tuple(stack));stack.clear()
    for raw in source.splitlines():
        if raw.startswith('0 FILE '):
            flush()
            module=raw[7:].lower().strip()
            assert module in MODULE14 and module not in blocks
            blocks[module]=[]
        elif raw.strip()=='0 NOFILE':
            flush();module=None
        elif raw.startswith(('0 STEP','0 ROTSTEP')):flush()
        elif raw.startswith('1 '):
            row=raw.split(maxsplit=14)
            assert len(row)==15 and module is not None
            code=row[14].strip().lower();color=int(row[1])
            mat=np.float64(row[2:14])
            assert np.isfinite(mat).all()and np.abs(mat).max()<10000
            assert re.fullmatch(r'[0-9]+[a-z]?\.dat',code)or code in MODULE14
            assert str(color)in library()[2]and transform_ok(mat[3:].reshape(3,3))
            stack.append((code,color,mat[:3],mat[3:].reshape(3,3)))
    flush()
    assert set(blocks)==set(MODULE14)
    assert all(len(v)==len(MODULE14[k][1])for k,v in blocks.items())
    return blocks
def origin14(page):
    matches=[(k,pages.index(page)+1)for k,(name,pages)in MODULE14.items()if page in pages]
    if len(matches)!=1:raise ValueError('page')
    return matches[0]
def expand14(module,last,origin,axes,ancestry=()):
    if module in ancestry or len(ancestry)>4:raise ValueError('loop')
    name,pages=MODULE14[module]
    assert 1<=last<=len(pages)
    for step,group in enumerate(parse14()[module][:last],1):
        for key,code,pos,mat in group:
            v=origin+axes@pos
            r=axes@mat
            if key in MODULE14:
                for obj in expand14(key,len(MODULE14[key][1]),v,r,ancestry+(module,)):
                    yield dict(obj,joined_on=pages[step-1])
            else:
                assert transform_ok(r)
                yield dict(design=key,color=code,center=v.tolist(),rot=r.flatten().tolist(),
                           module=name,step=step,page=pages[step-1],joined_on=pages[step-1])
@lru_cache(69)
def body14(page):
    k,last=origin14(page)
    rows=list(expand14(k,last,np.zeros(3),np.eye(3)))
    for i,row in enumerate(rows,1):row['slot']=i
    return rows
def additions14(page):
    return [r['slot']for r in body14(page)if r['joined_on']==page]
def index14():
    old=read09(OLD14/'manual-index.json')
    counts=Counter((int(row['manual_page']),k,int(row['color_code']))for k,values in old['designs'].items()for row in values for _ in range(row['quantity']))
    view={};observed=Counter();fail={}
    for k in old['designs']:
        try:local(k+'.dat')
        except (ValueError,AssertionError,KeyError)as e:fail[k]=type(e).__name__
    for page in range(1,70):
        module,step=origin14(page)
        rows=body14(page)
        changes=additions14(page)
        assert 0<len(changes)<=len(rows)
        direct=[r for r in rows if r['page']==page]
        observed.update((page,r['design'][:-4],r['color'])for r in direct)
        errors={r['design'][:-4]for r in rows}&set(fail)
        view[str(page)]=dict(module=MODULE14[module][0],local_step=step,shape=signature(rows),n=len(rows),
             unresolved=sorted(errors),direct=[r['slot']for r in direct],arrived=changes,rows=rows)
    assert counts==observed and sum(counts.values())==len(body14(69))
    return dict(**CREDIT14,plan=sha09(MIC14/'structure.ldr'),index=sha09(OLD14/'manual-index.json'),
        independent_photography=False,source=sha09(A14/'microscope14.py'),placements=sum(counts.values()),
        designs=len(old['designs']),unresolved=fail,pages=view)
def geometry14(page):
    from scopeprep11 import handed11
    rows=body14(page)
    return handed11(mesh_of(rows,signature(rows)))
def build14():
    meta=index14()
    print('parts',meta['placements'],'designs',meta['designs'],'missing designs',meta['unresolved'],flush=True)
    for pg in [1,5,31,34,36,57,61,66,69]:
        h=meta['pages'][str(pg)]
        print(pg,h['module'],h['local_step'],h['n'],'changed',len(h['arrived']),'unresolved',h['unresolved'],flush=True)
    frozen_file(MIC14/'pages.json',meta)
if __name__=='__main__':build14()
