"""Local copy of public connector annotations only. Never executes any code or imports anything from a download."""
from pathlib import Path
import sys,json,lzma,urllib.request as request,hashlib
from functools import lru_cache
A23=Path(__file__).resolve().parent
S23=A23/'private/v23'
CAT23=S23/'catalog'
REV23='23ddd7b1b8759d4c0b20b2a920beef4f8129f82d'
ROOT23='https://raw.githubusercontent.com/kulits/BrickNet/'+REV23+'/'
SOURCES23={
    'LICENSE':('LICENSE',1069,'61f0af59d85faf984b968d3dd48c29eac7e8516ddd1a437226b4548a2660fabd'),
    'labels.json.xz':('src/bricknet/_data/v1/labels.json.xz',235656,'e9e4ef30813a94fa166bba9e407c9434df57b950ee74ab938583b9c28d8417db'),
    'part_aliases.json.xz':('src/bricknet/_data/v1/part_aliases.json.xz',12724,'1f94db3b84091303f3eba2513f32925fc4c0af406c2008ca486f364c87e03a1b'),
    'part_names.json':('src/bricknet/_data/v1/part_names.json',1006113,'445bb0c5fec41fae29543d0fb2b7149da274a2017f10cc9eafdd4fd4df3e7c5e')}
def verify23(buf,n,digest):
    if len(buf)!=n or hashlib.sha256(buf).hexdigest()!=digest:raise ValueError('asset did not match the public catalog')
    return buf
class Fixed23(request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):return None
def pull23():
    if CAT23.resolve()!=A23/'private/v23/catalog':raise ValueError('directory')
    CAT23.mkdir(exist_ok=True,parents=True)
    op=request.build_opener(Fixed23)
    for key,(stem,n,digest)in SOURCES23.items():
        out=CAT23/key
        if out.is_symlink():raise ValueError('cache overlay')
        if not out.exists():
            u=ROOT23+stem
            with op.open(request.Request(u,headers={'User-Agent':'research-geometry'}),timeout=30)as reply:
                if reply.geturl()!=u:raise ValueError('unexpected source')
                raw=verify23(reply.read(n+1),n,digest)
            with out.open('xb')as f:f.write(raw)
        verify23(out.read_bytes(),n,digest)
@lru_cache(None)
def docs23(key):
    path=CAT23/key
    if path.resolve()!=A23/'private/v23/catalog'/key:raise ValueError('input')
    _,size,sig=SOURCES23[key]
    data=verify23(path.read_bytes(),size,sig)
    if key.endswith('.xz'):
        decoder=lzma.LZMADecompressor(memlimit=268435456)
        data=decoder.decompress(data,max_length=10000000)
        assert decoder.eof and not decoder.unused_data
    return json.loads(data)
def nonofficial23():
    return docs23('labels.json.xz')
if __name__=='__main__':
    if '--collect'in sys.argv:pull23()
    d=nonofficial23()
    alias=docs23('part_aliases.json.xz')['rows']
    b=json.loads((A23/'private/v19/validated.json').read_bytes())
    parts={r['part']for r in b['catalog'].values()}
    print('catalog parts',len(d),'31146 not direct',sorted(k for k in parts if k+'.dat'not in d))
    print('part aliases',[(r['src'],r['dst'])for r in alias if r['src']in parts and r['src']+'.dat'not in d])
    for k in ['3023','24201','67687','4600','29119']:
        print(k,docs23('part_names.json').get(k),str(d.get(k+'.dat'))[:300])
