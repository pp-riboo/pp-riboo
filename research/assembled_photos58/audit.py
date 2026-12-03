"""Validate all distributed split inputs and render a source-group aware contact sheet."""
import hashlib
import json
from collections import Counter
from pathlib import Path
from PIL import Image, ImageDraw

HERE=Path(__file__).resolve().parent

def main():
    photos=[]
    for name in ['train-dev','test','test-case']:
        p=HERE/(name+'.json');rows=json.loads(p.read_text('utf-8'))['photos'];photos.extend(rows)
        print(name,hashlib.sha256(p.read_bytes()).hexdigest(),len(rows),sum(len(r['regions']) for r in rows))
    assert len({r['sha256'] for r in photos})==len(photos)
    groups={}
    for r in photos:
        f=HERE/r['path'];assert hashlib.sha256(f.read_bytes()).hexdigest()==r['sha256']
        with Image.open(f) as im:
            assert not im.getexif() and not im.info
            assert list(im.size)==r['size']
        assert r['split']==groups.setdefault(r['group'],r['split'])
        for a in r['regions']:
            l,t,ri,b=a['bbox_xyxy_norm'];assert 0<=l<ri<=1 and 0<=t<b<=1
    print(Counter((r['split'],a['design_id']) for r in photos for a in r['regions']))
    panels=[]
    for key,caption in [('variety','Train: joined wall'),('paco-3020-12','Train: two joined plates'),('stack2','Holdout: six joined 2x4 bricks')]:
        r=next(v for v in photos if v.get('key')==key);im=Image.open(HERE/r['path']).copy();draw=ImageDraw.Draw(im)
        for a in r['regions']:
            draw.rectangle(a['bbox_xyxy'],outline='#04d9ff',width=2);draw.text(a['bbox_xyxy'][:2],a['design_id'], fill='#04151d',stroke_width=1,stroke_fill='white')
        if key=='stack2':im=im.crop((445,15,665,160))
        im.thumbnail((330,290));bg=Image.new('RGB',(350,330),'white');bg.paste(im,((350-im.width)//2,(290-im.height)//2));ImageDraw.Draw(bg).text((10,302),caption,fill='black');panels.append(bg)
    img=Image.new('RGB',(1050,330),'white');
    for i,p in enumerate(panels):img.paste(p,(i*350,0))
    img.save(HERE/'assembly-examples.jpg')

if __name__=='__main__':main()
