"""Read bounded slices of Oxford's public training archive. No login, no calls to other hosts."""
from source10 import *
import urllib.request,struct,time,sys,io
from concurrent.futures import ThreadPoolExecutor,as_completed
URL='https://www.robots.ox.ac.uk/~victor/data/MobileBrick/MobileBrick_Mar23.zip'
assert INDEX['url']==URL and INDEX['zip_bytes']==13128305497
X=T/'public'
def choose():
    jobs=[]
    for n,items in want().items():
        for stem in items:
            for typ,ext in [('image','jpg'),('mask','png'),('intrinsic','txt'),('pose','txt')]:
                key=f'train/{n}/{typ}/{stem}.{ext}';r=ROWS[key]
                assert 0<r['size']<6500000 and re.fullmatch('train/[0-9_]+/(image|mask|intrinsic|pose)/[0-9]+[.](jpg|png|txt)',key)
                jobs.append(r)
    return jobs
def path10(rec):return X/(rec['name'].split('/')[1])/(rec['name'].split('/')[2])/(Path(rec['name']).stem+('.png' if '/image/' in rec['name'] else Path(rec['name']).suffix))
def fmt10(data,typ):
    if typ in ('pose','intrinsic'):
        matrix=np.loadtxt(io.BytesIO(data));assert np.isfinite(matrix).all() and matrix.shape==((4,4) if typ=='pose' else (3,3))
        return data
    a=cv2.imdecode(np.frombuffer(data,'u1'),(cv2.IMREAD_COLOR if typ=='image' else cv2.IMREAD_GRAYSCALE)|cv2.IMREAD_IGNORE_ORIENTATION)
    assert a.shape[:2]==(1440,1920)
    a=cv2.resize(a[:,240:1680],(384,384),interpolation=cv2.INTER_AREA if typ=='image' else cv2.INTER_NEAREST)
    return cv2.imencode('.png',a)[1].tobytes()
def store_one(b,rec):
    assert valid(b,rec)
    p=path10(rec);p.parent.mkdir(parents=True,exist_ok=True)
    v=fmt10(b,rec['name'].split('/')[2])
    if p.exists():assert p.read_bytes()==v
    else:
        with p.open('xb') as w:w.write(v)
def ranges10(records):
    jobs=[]
    for r in sorted(records,key=lambda a:a['offset']):
        start=r['offset'];end=min(INDEX['zip_bytes']-1,start+30+len(r['name'].encode())+512+r['compressed'])
        if jobs and start-jobs[-1][1]<=65536 and end-jobs[-1][0]<8000000:
            jobs[-1][1]=max(end,jobs[-1][1]);jobs[-1][2].append(r)
        else:jobs.append([start,end,[r]])
    assert sum(j[1]-j[0]+1 for j in jobs)<520000000
    return jobs
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a):return None
def fetch10(job):
    st,end,entries=job
    if all(path10(r).exists()for r in entries):return len(entries)
    opener=urllib.request.build_opener(NoRedirect)
    for i in range(4):
        try:
            with opener.open(urllib.request.Request(URL,headers={'Range':f'bytes={st}-{end}'}),timeout=55) as response:
                assert response.status==206 and response.headers.get('Content-Range')==f'bytes {st}-{end}/'+str(INDEX['zip_bytes'])
                buf=response.read(end-st+2)
            assert len(buf)==end-st+1
            for rec in entries:
                offset=rec['offset']-st;assert buf[offset:offset+4]==b'PK\x03\x04'
                n,e=struct.unpack_from('<HH',buf,offset+26)
                assert buf[offset+30:offset+30+n].decode()==rec['name']
                loc=offset+30+n+e;payload=buf[loc:loc+rec['compressed']]
                assert len(payload)==rec['compressed'] and rec['compression']in(0,8)
                raw=payload if not rec['compression'] else zlib.decompressobj(-15).decompress(payload,rec['size']+1)
                store_one(raw,rec)
            return len(entries)
        except (urllib.error.URLError,TimeoutError,ConnectionError) as err:
            if i==3 or getattr(err,'code',None) in (403,401,404):raise
            time.sleep(1+i)
def download():
    rows=choose();jobs=ranges10(rows)
    print('files, jobs, bytes',len(rows),len(jobs),sum(j[1]-j[0]+1 for j in jobs),flush=True)
    frozen_file(T/'requested.json',dict(frames=want(),sha=PLAN['index_sha'],method='research only. No EXIF. Held-out RGBs chosen by even spacing among uncached indices.'))
    if '--plan' in sys.argv:return
    print('first',fetch10(jobs[0]),flush=True)
    if '--probe' in sys.argv:return
    count=0
    with ThreadPoolExecutor(5) as workers:
        for i,r in enumerate(workers.map(fetch10,jobs[1:])):
            count+=r
            if i%60==59:print('validated',count+len(jobs[0][2]),flush=True)
    files={str(path10(r).relative_to(T).as_posix()):sha09(path10(r))for r in rows}
    assert len(files)==800 and len(set(k for k in files if '/image/' in k))==200
    frozen_file(T/'capture-lock.json',dict(index=PLAN['index_sha'],queries=200,files=files))
    print('saved',len(files),flush=True)
if __name__=='__main__':
    try:download()
    except (urllib.error.URLError,ConnectionError,TimeoutError) as e:
        print('public download failed',type(e).__name__,getattr(e,'code',None),type(getattr(e,'reason',None)).__name__);sys.exit(2)
