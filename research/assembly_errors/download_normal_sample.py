"""Fetch bounded, evenly spaced HTTP Range windows of the official uncompressed archives.
No full 9-11 GB archive download. Source offsets and checksums are retained.
This intentionally samples data; it is not the complete official benchmark.
"""
from pathlib import Path
import argparse
import concurrent.futures
import hashlib
import io
import json
import re
import tarfile
import urllib.request

ROOT=Path(__file__).resolve().parent
SIZES={'train.tar':9655879680,'val.tar':4592240640,'test.tar':11199733760}
WINDOW=10*1024*1024

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--round',type=int,default=1,choices=[1,2]);args=parser.parse_args()
    links=json.loads((ROOT/'download-links.json').read_text())
    labels={}
    for name in SIZES:
        d=json.loads((ROOT/(name+'.labels.json')).read_text())
        labels[name]={image:{k:v[i] for k,v in d.items() if k!='images'} for i,image in enumerate(d['images'])}
    out=ROOT/'images/normal';out.mkdir(parents=True,exist_ok=True)
    cache=ROOT/'ranges';cache.mkdir(exist_ok=True)
    jobs=[]
    for name,size in SIZES.items():
        # Fixed sampling schedule, set before seeing model performance.
        count=12 if args.round==1 else 24
        for idx in range(count):
            start=int((size-WINDOW)*(idx+.5)/count)//512*512
            jobs.append((name,start))
    def fetch(job):
        name,start=job;path=cache/f'{name}-{start}.bin'
        if path.exists():data=path.read_bytes()
        else:
            request=urllib.request.Request(links[name],headers={
                'User-Agent':'Mozilla/5.0','Range':f'bytes={start}-{start+WINDOW-1}'})
            with urllib.request.urlopen(request,timeout=90) as response:
                if response.status!=206:raise ValueError('Server ignored Range; refusing full archive')
                data=response.read(WINDOW+1)
            if len(data)!=WINDOW:raise ValueError('Unexpected range length')
            path.write_bytes(data)
        records=[]
        for offset in range(0,len(data)-512,512):
            block=data[offset:offset+512]
            if b'/images/' not in block[:100]:continue
            try:info=tarfile.TarInfo.frombuf(block,'utf-8','strict')
            except (tarfile.InvalidHeaderError,ValueError,UnicodeError):continue
            base=Path(info.name).name
            if not info.isfile() or not re.fullmatch(r'\d{8}\.jpg',base):continue
            if offset+512+info.size>len(data):continue
            annotation=labels[name].get(base)
            if not annotation or not (1<=annotation['labels']<=22 and annotation['visibility']==3):continue
            image_bytes=data[offset+512:offset+512+info.size]
            target=out/f'{name[:-4]}-{base}';target.write_bytes(image_bytes)
            records.append({'path':str(target.relative_to(ROOT)).replace('\\','/'),'original_archive':name,
                'original_file':info.name,'archive_offset':start+offset+512,'size':info.size,
                'sha256':hashlib.sha256(image_bytes).hexdigest(),'annotation':annotation})
        print(name,start,'usable normals',len(records),flush=True)
        return records
    rows=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for result in pool.map(fetch,jobs):rows.extend(result)
    if args.round==2:
        (ROOT/'normal-sample-round2-manifest.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
        previous=json.loads((ROOT/'normal-sample-manifest.json').read_text())
        merged={r['path']:r for r in previous+rows}
        rows=list(merged.values())
    (ROOT/'normal-sample-manifest.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    report={'windows':len(jobs),'window_bytes':WINDOW,'download_bytes':len(jobs)*WINDOW,
            'normal_records':len(rows),'participants':sorted({r['annotation']['recs'][:2] for r in rows}),
            'sampling':f'round {args.round}: {count} fixed evenly spaced 10MiB ranges from each original train/val/test tar; complete members only'}
    (ROOT/f'normal-sample-report-round{args.round}.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
