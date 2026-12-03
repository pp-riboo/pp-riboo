"""Anonymous bounded public data download; never uploads or reads credentials."""
import urllib.request,json,hashlib,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parent
REPO='nathankimnguyen412/houdini-lego-sdg'
def fetch(url,limit):
    for attempt in range(4):
        try:
            req=urllib.request.Request(url,headers={'User-Agent':'public-research-fetch'})
            with urllib.request.urlopen(req,timeout=45) as r:data=r.read(limit+1)
            if len(data)>limit:raise ValueError('Public file exceeds cap')
            return data
        except Exception:
            if attempt==3:raise
            time.sleep(1+attempt)
def main():
    out=ROOT/'public';out.mkdir(exist_ok=True);pin=out/'source-pin.json'
    if not pin.exists():
        meta=json.loads(fetch('https://huggingface.co/api/datasets/'+REPO,2_000_000));pin.write_text(json.dumps({'commit':meta['sha'],'license':'CC BY4.0','repository':REPO}),encoding='utf-8')
    revision=json.loads(pin.read_text())['commit'];base='https://huggingface.co/datasets/'+REPO+'/resolve/'+revision+'/';annpath=out/'v3-annotations.json'
    if not annpath.exists():annpath.write_bytes(fetch(base+'v3/annotations.json',100_000_000))
    a=json.loads(annpath.read_bytes());assert len(a['images'])==3000 and len(a['categories'])==7;(out/'images').mkdir(exist_ok=True);print('SDG v3',len(a['images']),'images',len(a['annotations']),'instances',flush=True)
    def one(item):
        name=item['file_name'];p=(out/'images'/name).resolve();assert p.is_relative_to(out.resolve()) and '/' not in name and '\\' not in name
        if not p.exists():p.write_bytes(fetch(base+'v3/images/'+name,1_500_000))
        blob=p.read_bytes();assert blob[:8]==b'\x89PNG\r\n\x1a\n';return {'id':item['id'],'path':p.relative_to(ROOT.parent).as_posix(),'bytes':len(blob),'sha256':hashlib.sha256(blob).hexdigest(),'source':'v3/images/'+name}
    rows=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for job in as_completed([pool.submit(one,r) for r in a['images']]):
            rows.append(job.result())
            if len(rows)%250==0:print('acquired',len(rows),'/',len(a['images']),flush=True)
    assert sum(r['bytes'] for r in rows)<1_500_000_000
    report={'source':'https://huggingface.co/datasets/'+REPO,'source_commit':revision,'license':'CC BY4.0','images':len(rows),'instances':len(a['annotations']),'categories':a['categories'],'records':sorted(rows,key=lambda r:r['id']),'annotation_sha256':hashlib.sha256(annpath.read_bytes()).hexdigest(),'bytes':sum(r['bytes'] for r in rows),'personal_data_submitted':False,'uploads':False,'purpose':'Foreground coverage of seven part shapes, not assembly-missing annotations'};(ROOT/'acquisition.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print('acquisition complete',report['bytes'],'bytes',flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:print('Public acquisition failed',type(e).__name__,getattr(e,'code',''),flush=True);sys.exit(1)
