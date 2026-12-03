"""Fetch the v4 public archive without credentials; retain sampled cropped real photos for training only."""
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
import zipfile
from PIL import Image, ImageDraw, ImageOps

HERE=Path(__file__).resolve().parent
SLUG='pacogarciam3/lego-brick-sorting-image-recognition'
SOURCE='https://www.kaggle.com/datasets/'+SLUG

def main():
    meta=json.load(urlopen('https://api.kaggle.com/v1/datasets/view/'+SLUG,timeout=30))
    assert meta['licenseName']=='CC BY-SA 3.0' and meta['currentVersionNumber']==4
    u='https://api.kaggle.com/v1/datasets/download/'+SLUG+'?datasetVersionNumber=4'
    dataset=urlopen(u,timeout=45)
    assert dataset.headers.get('Content-Type') not in ('application/json','text/html')
    print('download bytes',dataset.headers.get('Content-Length'),flush=True)
    raw=dataset.read(1_000_000_001);assert len(raw)<1_000_000_001
    archive=zipfile.ZipFile(io.BytesIO(raw)); print('archive',len(raw),archive.namelist()[:3],flush=True)
    out=[]; gallery=Image.new('RGB',(8*138,4*130),'white');draw=ImageDraw.Draw(gallery)
    for label,design in [('Brick_2x4','3001'),('Plate_2x4','3020')]:
        pool=sorted(n for n in archive.namelist() if f'/Cropped Images/{label}/' in '/'+n and n.lower().endswith(('.jpg','.png','.jpeg')))
        assert len(pool)>=16,(label,len(pool),archive.namelist()[:5]); selected=[pool[round(i*(len(pool)-1)/15)] for i in range(16)]
        for i,fn in enumerate(selected):
            orig=archive.read(fn); im=ImageOps.exif_transpose(Image.open(io.BytesIO(orig))).convert('RGB');im.thumbnail((800,800));im.info.clear()
            name=f'paco-{design}-{i:02}.png';dest=HERE/'sources'/name; im.save(dest)
            if i==0: print(label,im.size,flush=True)
            r=dict(key=name[:-4],title=label,source=SOURCE,archive_member=fn,source_sha256=hashlib.sha256(orig).hexdigest(),path='sources/'+name,size=list(im.size),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),split='train',group='garcia-sorting-capture',artist='Francisco Garcia',license='CC BY-SA 3.0',license_url='https://creativecommons.org/licenses/by-sa/3.0/',regions=[dict(design_id=design,bbox_xyxy=[0,0,*im.size],bbox_xyxy_norm=[0,0,1,1],context='source_provided_single_part_crop',evidence='Photographer folder with shape and stud count. The box is the whole supplied classification crop; not a tight object detection target.')]); out.append(r)
            j=len(out)-1;im.thumbnail((133,105));x=(j%8)*138;y=(j//8)*130;gallery.paste(im,(x,y));draw.text((x+3,y+106),name,fill='black')
    (HERE/'paco-train.json').write_text(json.dumps(dict(photos=out,archive_sha256=hashlib.sha256(raw).hexdigest()),indent=2),encoding='utf-8'); gallery.save(HERE/'paco-review.jpg')

if __name__=='__main__':main()
