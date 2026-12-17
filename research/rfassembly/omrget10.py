"""Offline research copy of a pinned public LDraw OMR JSONL. Never execute or unpack user-provided paths."""
from pathlib import Path
import urllib.request,urllib.error,urllib.parse,json,re,sys,hashlib,time
from collections import Counter
A=Path(__file__).resolve().parent
O=A/'private/v10/omrbank'
BULK=O/'sets.jsonl'
REV='1a6ad2a6011d59188ad0c733876999c9812d5594'
BASE='https://huggingface.co/datasets/DylanRiden/sets_lego_omr_full'
URI=f'{BASE}/resolve/{REV}/sets_lego_omr_full.jsonl'
LENGTH=217857197
EXPECTED='02ba2d479cb2b590515111585ef5da3e12bcbc404449167a5d52cdcd0873a457'
class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,q,*a):
        u=urllib.parse.urlparse(a[-1])
        if u.scheme!='https' or not(u.hostname=='huggingface.co'or str(u.hostname).endswith('.hf.co')):return None
        return super().redirect_request(q,*a)
def verify():
    assert BULK.stat().st_size==LENGTH
    with BULK.open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==EXPECTED
def acquire():
    if BULK.exists():verify();return
    O.mkdir(exist_ok=True,parents=True)
    # No remote JS, local credentials, cloud services, tracking client or upload.
    chunk=8*1024**2
    data=bytearray()
    for start in range(0,LENGTH,chunk):
        end=min(LENGTH,start+chunk)-1
        for rep in range(4):
            try:
                route=URI+f'?download=true&range={start}-{end}'
                q=urllib.request.Request(route,headers={'Range':f'bytes={start}-{end}'})
                with urllib.request.build_opener(SafeRedirect).open(q,timeout=80)as resp:
                    assert resp.status==206 and resp.headers['Content-Range']==f'bytes {start}-{end}/{LENGTH}'
                    b=resp.read(end-start+2)
                    assert len(b)==end-start+1
                    data+=b;break
            except (urllib.error.URLError,TimeoutError,ConnectionError)as e:
                if rep==3 or getattr(e,'code',0) in (401,403,404):raise
                time.sleep(1+rep)
        if start%(chunk*5)==0:print('public bytes',len(data),flush=True)
    assert len(data)==LENGTH and hashlib.sha256(data).hexdigest()==EXPECTED
    with BULK.open('xb')as f:f.write(data)
    verify()
def every():
    verify()
    with BULK.open('r',encoding='utf8')as f:
        for j,line in enumerate(f):
            assert len(line)<30000000
            r=json.loads(line);assert isinstance(r['mpd_content'],str)
            yield j,r
def summary():
    rows=[]
    for j,r in every():
        txt=r['mpd_content'];rows.append((r['set_num'],txt.count('0 STEP'),txt.count('0 FILE'),len(txt)))
    print('verified',len(rows),len(set(r[0]for r in rows)),sum(v[1]>=4 for v in rows))
    print([r for r in rows if r[0].split('-')[0]in ('31146','31027','31040','21340','10696')])
if __name__=='__main__':
    try:
        if '--acquire'in sys.argv:acquire()
        summary()
    except (urllib.error.URLError,TimeoutError,ConnectionError)as e:
        print('public access',type(e).__name__,getattr(e,'code',0),type(getattr(e,'reason',None)).__name__)
        sys.exit(2)
