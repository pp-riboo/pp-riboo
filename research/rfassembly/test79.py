"""Strict on-device PC service, optional assembly and reference validation on the original public bytes."""
from check72 import *
from source67 import sha
from collections import Counter
from tools79 import link_table
Y=P/'v79'
def public79(i):
    assert isinstance(i,int)and 0<=i<440
    return (P/'v05/frames'/f'{i}.png').read_bytes()
def bag79(album,queries):
    assert 0<len(queries)<=3
    parts=queries+[b'']*(3-len(queries))+album
    return struct.pack('<'+'I'*(len(parts)+1),len(album),*map(len,parts))+b''.join(parts)
def extra79(s):
    q=join47(b'X')
    for tag in ['','z','../','join2','references ']:
        exchange47(s,body=q,patch={'X-Review':tag},code=400)
    for count in (0,8,31,49,255):
        value=bag79([b'x']*count,[b'1'])
        exchange47(s,body=value,patch={'X-Review':'references'},code=422)
    exchange47(s,body=q,patch={'X-Review':'references','X-Search':'1'},code=400)
    exchange47(s,body=q,patch={'X-Review':'join','X-Stage':'truck-01'},code=422)
    exchange47(s,body=q,patch={'X-Review':'join','X-Part':'T113'},code=400)
    exchange47(s,body=bag79([public79(1)]*32,[public79(2)]),patch={'X-Review':'references'},code=422)
    print('malformed, duplicate, conflicting and unsupported inputs rejected',flush=True)
def test_albums(s):
    info=rd(P/'v74/policy.json')['groups']
    audit=rd(P/'v74/fit/paired.json')['rows']
    actual=[];t=perf_counter()
    control={};predicted={}
    for n in ('Pig','Elephant'):
        plan=info[n];keys=plan['queries'];album=[public79(i)for i in plan['bank']]
        for a in range(0,len(keys),3):
            selected=keys[a:a+3]
            data=bag79(album,[public79(k)for k in selected])
            r=exchange47(s,body=data,patch={'X-Review':'references'})
            assert not r['automatic']and r['mode']=='references'and r['count']==len(album)
            for slot,num in zip(('first','angle','again'),selected):
                expected=next(v for v in audit if v['frame']==num)['reference']
                v=r[slot];shown=v['status']=='PHOTO_SIGNAL';point=v.get('point')
                match=shown==expected['show']
                matched=(not shown and not point)or (shown and all(int(x*384)==y for x,y in zip(point,expected['xy'])))
                assert not v['automatic']and 'suggested' not in v
                # Every query alone and as a member of a recheck must return the same point.
                lone=exchange47(s,body=bag79(album,[public79(num)]),patch={'X-Review':'references'})
                control[str(num)]=lone['first']
                predicted[str(num)]=v
                actual.append(dict(code=n,status=v['status'],same_signal=match,same_position=matched))
        print(n,len(keys),'via loopback',round(perf_counter()-t),flush=True)
        other='Elephant'if n=='Pig'else'Pig'
        data=bag79(album,[public79(k)for k in info[other]['queries'][:3]])
        r=exchange47(s,body=data,patch={'X-Review':'references'})
        assert all(r[key]['status']=='RETAKE'and r[key]['point']is None for key in ('first','angle','again'))
    result=dict(test='MAD-Real stored public data only, all previously scored physical cases. API consistency; no claim about 31146.',
        same=sum(q['same_signal']for q in actual),same_position=sum(q['same_position']for q in actual),different_product_rejected=6,
        counts=dict(Counter(q['status']for q in actual)),n=len(actual))
    save(Y/'endpoint.json',dict(solo=control,batch=predicted))
    assert control==predicted and len(predicted)==45
    result['single_and_recheck_equal']=True
    for name in ('Pig','Elephant'):
        rows=[x for x in audit if x['name']==name]
        missing=sum(x['missing'] for x in rows);marked=false_alarm=location=0
        for x in rows:
            i=x['frame'];p=predicted[str(i)]
            if p['status']!='PHOTO_SIGNAL':continue
            if not x['missing']:false_alarm+=1;continue
            marked+=1;u,v=[int(c*384)for c in p['point']]
            from PIL import Image
            with Image.open(P/'v05/frames'/f'{i}-gt.png')as mask:location+=int(mask.getpixel((u,v))>0)
        result[name]=dict(n=len(rows),missing=missing,shown=marked,located=location,normal_alerts=false_alarm)
    print(result,flush=True);save(Y/'verified-album.json',result)
def example79(s):
    from focus67 import rawpic
    rows={}
    expected=rd(P/'v76/measured.json')
    cases=rd(P/'v66/cases.json')
    for key,goal in cases['target'].items():
        after=cases['after'].get(key)
        data=join47(rawpic(key),b'',rawpic(after)if after else b'')
        r=exchange47(s,body=data,patch={'X-Review':'join','X-Stage':goal})
        assert r['first']['status']==expected['earlier'][key]and not r['automatic']
        a=r['first']['reference']
        if a.get('available'):
            from map55 import decode55
            lab=decode55(a);assert lab.any()and int(lab.max())<=len(a['slots'])
        if after:
            single=exchange47(s,body=join47(rawpic(after)),patch={'X-Review':'join','X-Stage':goal})
            assert r['again']==single['first']
            lone=exchange47(s,body=join47(rawpic(key)),patch={'X-Review':'join','X-Stage':goal})
            assert r['first']==lone['first']
        rows[key]=dict(current=r['first']['status'],overlay=a.get('available'),recheck=r.get('comparison'),parts=r['added'],
                after=r['again']['status'] if after else None,
                offline_after=expected['typical'][after] if after else None)
        print(key,goal,rows[key],flush=True)
    save(Y/'joins.json',rows)
def run():
    flags=sys.argv[1:];assert set(flags)<={'albums','join','transport'}
    with redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
        e=None if flags==['transport']else chosen47()
    with Local47(e,preview=preview72)as s:
        thread=threading.Thread(target=s.serve_forever,daemon=True);thread.start()
        try:
            transport(s);extra79(s)
            if 'albums'in flags:test_albums(s)
            if 'join'in flags:example79(s)
        finally:s.shutdown();thread.join(5)
    print('closed',flush=True)
if __name__=='__main__':run()
