"""Local protocol, camera, crop, point, stage, error and recheck smoke tests. No default browser profile."""
from check47 import *
import check47,preview72,base64
from source67 import P,rd,save,filehash
OUT=P/'v72'
def transport(s):
    protocol47(s)
    blob=join47((BUNDLE/'truck-before.png').read_bytes())
    exchange47(s,'GET','/locate',404)
    for key,v,code in [('Origin','https://example.invalid',403),('X-Riboo','x',403),('X-Object','../abc',400),
                       ('X-Object','5',400),('X-Object','-1',400),('X-Object','',400)]:
        exchange47(s,path='/locate',code=code,body=blob,patch={key:v})
    exchange47(s,path='/locate',code=422,body=join47(b'123',b'123'))
    assert b'__SESSION_KEY__'not in s.page
    print('preview transport OK',flush=True)
def photos(s):
    from focus67 import rawpic,review_keys
    predictions={};before=perf_counter()
    for key in review_keys():
        data=rawpic(key)
        item=exchange47(s,path='/locate',body=join47(data))
        assert not item['automatic']
        for box in item['boxes']:
            for region in box.values():assert all(0<=q<=1 for q in region)
        if item['state']in ('NO_TARGET','MULTIPLE','UNCERTAIN'):assert not item['stages']
        predictions[key]=item
        print(key,item['state'],item['stages'][:1],round(perf_counter()-before,1),flush=True)
    save(OUT/'observations.json',predictions)
    clicks={}
    for k,v in predictions.items():
        if v['state']in ('MULTIPLE','UNCERTAIN'):
            for i in range(len(v['boxes'])):
                rec=exchange47(s,path='/locate',body=join47(rawpic(k)),patch={'X-Object':str(i)})
                clicks[k+'-'+str(i)]=rec['stages']
    save(OUT/'alternatives.json',clicks)
    print('manual choices',clicks,flush=True)
    # Step estimates are consulted only after saving all outputs.
    cases=rd(P/'v66/cases.json')
    for name in ('clear','challenging'):
        truth=cases[name];hit=[k for k,v in truth.items()if v in predictions[k]['stages'][:1]]
        print(name,len(truth),hit,flush=True)
    original=rd(P/'v66/point-score.json')
    scores=[]
    for q in original:
        result=exchange47(s,path='/identify',body=join47(rawpic(q['k'])),patch={'X-Tap-X':str(q['x']),'X-Tap-Y':str(q['y'])})
        assert result['source']=='photo_shape'and not result['automatic']
        scores.append(result['suggestions'])
    save(OUT/'points.json',scores)
    print('consistent point results',sum(row==r['pred'] for row,r in zip(scores,rd(P/'v68/taps/replay.json')['pred'],strict=True)),len(scores))
def probe72(s,mode):
    from focus67 import rawpic
    template=(Path(__file__).parent/'qa72.js').read_text('utf-8')
    b64=lambda key:base64.b64encode(rawpic(key)).decode('ascii')
    script=template.replace('FIRST72',b64('p10')).replace('NEXT72',b64('p06'))
    script=script.replace('SHOT72','true'if mode=='screen'else 'false')
    previous=check47.PROBE47,check47.OUT47
    try:
        check47.OUT47=OUT/'checks'
        check47.PROBE47='<img hidden src="/waiting" alt=""><script>'+script+'</script>'
        browser47(s,{'screen':'live','small':'compact','browser':'ui'}[mode])
    finally:check47.PROBE47,check47.OUT47=previous
def main(names):
    assert names and set(names)<=set(('transport','model','photos','browser','screen','small','old'))
    with redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
        e=None if names==['transport']else chosen47()
    with Local47(e,preview=preview72)as s:
        t=threading.Thread(target=s.serve_forever,daemon=True);t.start()
        try:
            transport(s)
            for name in names:
                if name=='transport':continue
                if name=='model':model47(s)
                elif name=='photos':photos(s)
                elif name=='old':browser47(s,'ui')
                else:probe72(s,name)
        finally:s.shutdown();t.join(6)
    print('service closed',flush=True)
if __name__=='__main__':main(sys.argv[1:])
