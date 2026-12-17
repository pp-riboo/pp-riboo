"""Bounded, unsigned pull of three CC BY-SA 4.0 evaluation sources. No other hosts, no sent files."""
from pathlib import Path
import urllib.request as req,hashlib,json,ssl,time
A14=Path(__file__).resolve().parent
MIC14=A14/'private/v14/microscope'
REV14='0e6623f4b63189a9c3a7b7cf77c4ef41cf0bd191'
BASE14='https://raw.githubusercontent.com/tobetz/LegoMicroscope/'+REV14+'/'
TARGET14={
  'Just_Plans_and_Parts/Mikroscope_plan.ldr':('structure.ldr','a45f8a2511ccb9a64ae1da194b92e6cf407afef178d10f0ce75fa383797f3656',250000),
  'Just_Plans_and_Parts/Mikroscope_plan.pdf':('manual.pdf','dd2652fc9f0fc6ef9bcd92e19377ee68fd74218e3288df2a347f4bc1d13c0c08',64000000),
  'Images/build.gif':('build.gif','c13d6f04756c60de036ef9d4eff2786e9627034a',4800000)}
class StopRedirect(req.HTTPRedirectHandler):
    def redirect_request(self,*a):return None
def approved14(k,data):
    file,sha,cap=TARGET14[k]
    assert 0<len(data)<=cap
    ident=hashlib.sha1(('blob %d'%len(data)).encode()+b'\0'+data).hexdigest()if len(sha)==40 else hashlib.sha256(data).hexdigest()
    assert ident==sha, 'unrecognized publisher object'
    return file
def bytes14(name):
    items=[k for k,v in TARGET14.items()if v[0]==name]
    assert len(items)==1
    b=(MIC14/name).read_bytes()
    assert approved14(items[0],b)==name
    return b
def fetch14():
    MIC14.mkdir(exist_ok=True,parents=True)
    op=req.build_opener(StopRedirect)
    for k,(name,digest,cap) in TARGET14.items():
        p=MIC14/name
        if not p.exists():
            try:
                with op.open(BASE14+k,timeout=45)as response:
                    assert response.status==200
                    raw=response.read(cap+1)
            except OSError as e:
                print('public source unavailable',name,type(e).__name__,getattr(e,'code',None))
                raise SystemExit(1)
            assert approved14(k,raw)==name
            with p.open('xb')as f:f.write(raw)
        print('ok',name,len(bytes14(name)),flush=True)
if __name__=='__main__':fetch14()
