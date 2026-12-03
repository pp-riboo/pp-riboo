"""Anonymous, bounded public COCO acquisition; no credentials or environment identifiers."""
import urllib.request,json,hashlib,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parent
BASE='https://huggingface.co/datasets/nathankimnguyen412/houdini-lego-sdg/resolve/main/'
def fetch(path,limit):
    req=urllib.request.Request(BASE+path,headers={'User-Agent':'public-research-fetch'})
    with urllib.request.urlopen(req,timeout=45) as r:data=r.read(limit+1)
    if len(data)>limit:raise RuntimeError('Public file exceeds cap')
    return data
def main():
    out=ROOT/'public';out.mkdir(exist_ok=True);path=out/'v2-annotations.json'
    if not path.exists():path.write_bytes(fetch('v2/annotations.json',30_000_000))
    a=json.loads(path.read_bytes());assert len(a['images'])==1000;print('Public SDG v2',len(a['images']),'images',len(a['annotations']),'instances',flush=True)
    (out/'images').mkdir(exist_ok=True)
    def one(item):
        name=item['file_name'];p=(out/'images'/name).resolve();assert p.is_relative_to(out.resolve()) and '/' not in name and '\\' not in name
        if not p.exists():p.write_bytes(fetch('v2/images/'+name,1_500_000))
        blob=p.read_bytes();assert blob[:8]==b'\x89PNG\r\n\x1a\n';return {'id':item['id'],'path':p.relative_to(ROOT.parent).as_posix(),'bytes':len(blob),'sha256':hashlib.sha256(blob).hexdigest(),'source':'v2/images/'+name}
    rows=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for f in as_completed([pool.submit(one,r) for r in a['images']]):
            rows.append(f.result())
            if len(rows)%100==0:print('acquired',len(rows),flush=True)
    assert sum(r['bytes'] for r in rows)<1_000_000_000
    report={'source':'https://huggingface.co/datasets/nathankimnguyen412/houdini-lego-sdg','license':'CC BY 4.0','images':len(rows),'instances':len(a['annotations']),'records':sorted(rows,key=lambda r:r['id']),'annotation_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'personal_data_submitted':False,'uploads':False,'purpose':'Foreground segmentation only; synthetic scattered bricks, not actual assembly-missing labels'};(ROOT/'acquisition.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print('acquisition complete',sum(r['bytes'] for r in rows),'bytes',flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:print('Acquisition failed',type(e).__name__,getattr(e,'code',''),flush=True);sys.exit(1)
