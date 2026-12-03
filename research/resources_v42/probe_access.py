"""Anonymous source checks; no local credentials, bounded downloads."""
from pathlib import Path
import json, urllib.request, urllib.parse, re, ssl, hashlib
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
def probe(item):
    name,url,headers=item
    try:
        with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=35) as r:
            data=r.read(200_000)
            result=dict(name=name,status=r.status,content_type=r.headers.get('Content-Type'),content_range=r.headers.get('Content-Range'),length=r.headers.get('Content-Length'),bytes_read=len(data))
        (ROOT/'sources'/f'{name}.bin').write_bytes(data)
    except Exception as e:
        result=dict(name=name,error=type(e).__name__,reason=str(getattr(e,'reason',getattr(e,'code','')))[:250])
    print(result,flush=True)
    return result
def main():
    html=(ROOT/'sources/eca-download.txt').read_text()
    pairs=re.findall(r'<input[^>]+name="([^"]+)"[^>]+value="([^"]*)"',html)
    url='https://drive.usercontent.google.com/download?'+urllib.parse.urlencode(dict(pairs))
    jobs=[('eca-range',url,{'Range':'bytes=-131072'})]
    for host in ['https://www.paris.inria.fr','https://paris.inria.fr']:
        jobs.append(('megapose-'+str(len(jobs)),host+'/archive_ylabbeprojectsdata/megapose/megapose-models/',{}))
    jobs += [('hf-models','https://huggingface.co/api/models?search=megapose',{}),
             ('lego3d-card','https://huggingface.co/datasets/egnch/lego-3d/raw/main/README.md',{}),
             ('lego3d-renders','https://huggingface.co/api/datasets/egnch/lego-3d/tree/main/renders',{}),
             ('mrta-card','https://huggingface.co/datasets/voxreality/vox_arta_lego_v2/raw/main/README.md',{})]
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(probe,jobs))
    (ROOT/'sources/access.json').write_text(json.dumps(rows,indent=2))
    p=ROOT/'sources/manifest.json';rows=json.loads(p.read_text())
    for r in rows:
        if r['name']=='megapose-rclone':
            r['upstream_sha256']=r['sha256'];b=(ROOT/'sources/megapose-rclone.txt').read_bytes()
            r.update(sha256=hashlib.sha256(b).hexdigest(),bytes=len(b),sanitized=True)
    p.write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
