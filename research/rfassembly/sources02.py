from pathlib import Path
import urllib.request as u, json, zipfile,io,hashlib
from PIL import Image,ImageOps
from collections import Counter
P=Path(__file__).resolve().parent/'private'/'v02'
P.mkdir(parents=True,exist_ok=True)
def fetch(url):return u.urlopen(url,timeout=90)
def cad():
    url="https://datasets-server.huggingface.co/rows?dataset=AvaLovelace%2FStableText2Brick&config=default&split=train&offset=0&length=100"
    data=json.load(fetch(url))
    print(str(data["rows"][0]["row"]["bricks"])[:380],flush=True)
    (P/'structures.json').write_text(json.dumps([dict(shape=a['row']['bricks'],category=a['row']['category_id'],obj=a['row']['object_id']) for a in data['rows']]))
    print(list(data["rows"][0]["row"]),flush=True)
    print([p['name'] for p in json.load(fetch("https://api.github.com/repos/kulits/ldraw-parts/contents/ldraw/models")) if p["name"].lower().endswith((".mpd",".ldr"))][:30],flush=True)
def real():
    slug="pacogarciam3/lego-brick-sorting-image-recognition"
    meta=json.load(fetch("https://api.kaggle.com/v1/datasets/view/"+slug))
    assert meta['licenseName']=='CC BY-SA 3.0' and meta['currentVersionNumber']==4
    b=fetch("https://api.kaggle.com/v1/datasets/download/"+slug+"?datasetVersionNumber=4").read(1000000001)
    print(len(b),flush=True)
    assert hashlib.sha256(b).hexdigest()==json.loads((P.parents[2]/"assembled_photos58/paco-train.json").read_text())["archive_sha256"]
    ar=zipfile.ZipFile(io.BytesIO(b));out=P/"real";out.mkdir(exist_ok=True)
    groups=Counter()
    for f in sorted(ar.namelist()):
        if '/Cropped Images/' not in '/'+f or not f.lower().endswith(('.jpg','.png','.jpeg')):continue
        g=f.split('/')[-2]
        if g in ('Brick_2x4','Plate_2x4') or groups[g]>=25:continue
        im=ImageOps.exif_transpose(Image.open(io.BytesIO(ar.read(f)))).convert('RGB')
        im.thumbnail((500,500));im.info.clear()
        im.save(out/("%04d.png"%sum(groups.values())))
        groups[g]+=1
    (P/'classes.json').write_text(json.dumps(groups))
    print(groups)
if __name__=='__main__':
    try:cad()
    except Exception as e: print(type(e).__name__,str(e)[:80],flush=True)
    real()
