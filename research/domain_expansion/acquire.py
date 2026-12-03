"""Ungated public data acquisition; outputs confined to this experiment."""
import hashlib, importlib.util, json, shutil, urllib.request, zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
def dump(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def fetch(url,p,checksum=None):
    p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        temp=p.with_suffix(p.suffix+'.partial')
        with urllib.request.urlopen(url,timeout=180) as r, temp.open('wb') as f:
            shutil.copyfileobj(r,f,1024*1024)
        temp.replace(p)
    data=p.read_bytes()
    if checksum:
        kind,value=checksum.split(':'); assert hashlib.new(kind,data).hexdigest()==value,p
    return {'path':str(p.relative_to(ROOT)),'url':url,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
def origami():
    out=ROOT/'origami';out.mkdir(exist_ok=True)
    url='https://zenodo.org/api/records/20526453'
    with urllib.request.urlopen(url,timeout=60) as r: meta=json.load(r)
    assert meta['metadata']['license']['id']=='cc-by-4.0'
    dump(out/'source.json',meta)
    def one(f):
        if f['key']=='train.zip' and not (out/'train.zip').exists():
            import download_origami_ranges
            download_origami_ranges.main()
        p=out/f['key']; rec=fetch(f['links']['self'],p,f['checksum'])
        if p.suffix=='.zip':
            base=(out/'extracted').resolve();base.mkdir(exist_ok=True)
            with zipfile.ZipFile(p) as z:
                for member in z.infolist():
                    dest=(base/member.filename).resolve()
                    if not dest.is_relative_to(base): raise ValueError('unsafe archive path')
                    if not member.is_dir():
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        if not dest.exists(): dest.write_bytes(z.read(member))
        print('origami acquired',f['key'],rec['bytes'],flush=True);return rec
    with ThreadPoolExecutor(max_workers=3) as pool: rows=list(pool.map(one,meta['files']))
    dump(out/'acquisition.json',{'license':'CC-BY-4.0','records':rows})
def lego():
    spec=importlib.util.spec_from_file_location('download',ROOT.parent/'lego_mad_v2/download_data.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    for cat in ['Bear','Puppy','Turtle','Whale']:
        out=ROOT/'lego'/cat;out.mkdir(parents=True,exist_ok=True)
        (out/'weights').mkdir(exist_ok=True)
        for f in ['resnet18-f37072fd.pth','LICENSE-torchvision.txt']:
            if not (out/'weights'/f).exists(): shutil.copyfile(ROOT.parent/'lego_mad_v2/weights'/f,out/'weights'/f)
        m.ROOT=out;m.CATEGORIES=(cat,);m.main()
if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(origami),pool.submit(lego)]
        for j in jobs:j.result()
