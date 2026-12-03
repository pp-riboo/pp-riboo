"""Download selected LEGO originals; retain only upright, resized RGB pixels and public credits."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
import hashlib
import io
import json
import sys
from urllib.request import Request, urlopen
from PIL import Image, ImageDraw, ImageOps
import time

HERE = Path(__file__).resolve().parent
FILES={'variety':'LEGO-02.jpg','mixed':'2 duplo lego bricks.jpg','base':'LEGO-01.jpg',
       'stack2':'Lego bricks in Lego House.jpg'}

def get(item):
    key,name=item
    n=name.replace(' ','_'); md=hashlib.md5(n.encode()).hexdigest();url='https://upload.wikimedia.org/wikipedia/commons/'+md[0]+'/'+md[:2]+'/'+quote(n)
    if key in ('base','stack2'):
        url=url.replace('/commons/','/commons/thumb/')+'/960px-'+quote(n)
        time.sleep(.6)
    try:
        with urlopen(Request(url,headers={'User-Agent':'LEGOPhotoStudy/1.0 (educational image analysis)'}),timeout=25) as response:
            content=response.read()
    except OSError as ex:
        print(key,str(ex));return None
    photo=ImageOps.exif_transpose(Image.open(io.BytesIO(content))).convert('RGB');photo.thumbnail((1500,1500)); photo.info.clear()
    if key=='stack2':
        photo=photo.crop((0,round(photo.height/6),photo.width,photo.height))
    path=HERE/'sources'/f'{key}.png';photo.save(path)
    data=dict(key=key,title=name,url=url,source_sha256=hashlib.sha256(content).hexdigest(),path='sources/'+key+'.png',size=photo.size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if key=='stack2':data['source_crop_xyxy_thumbnail']=[0,120,960,720]
    return data

def montage(keys):
    frame=Image.new('RGB',(3*375,((len(keys)+2)//3)*315),'white');draw=ImageDraw.Draw(frame)
    for i,k in enumerate(keys):
        im=Image.open(HERE/'sources'/f'{k}.png'); im.thumbnail((370,280)); x=(i%3)*375;y=(i//3)*315
        frame.paste(im,(x,y));draw.text((x+5,y+280),k,fill='black')
    frame.save(HERE/'inspection.jpg')

if __name__=='__main__':
    (HERE/'sources').mkdir(exist_ok=True)
    items=list(FILES.items()) if not sys.argv[1:] else [(k,FILES[k]) for k in sys.argv[1:] if k!='--thumb']
    with ThreadPoolExecutor(1) as pool: rows=[x for x in pool.map(get,items) if x]
    p=HERE/'origins.json'; old=json.loads(p.read_text('utf-8')) if p.exists() else {};old.update({r['key']:r for r in rows});p.write_text(json.dumps(old,indent=2),encoding='utf-8')
    if old:montage(list(old))
    print(list(old))
