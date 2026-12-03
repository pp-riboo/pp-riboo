"""Anonymous, local-only photographic evaluation; no training/republication grant inferred."""
from pathlib import Path
from urllib.request import Request,urlopen
from io import BytesIO
import json,hashlib
from PIL import Image,ImageDraw
area=Path(__file__).resolve().parent;dest=area/'public';dest.mkdir(exist_ok=True)
source='https://brickset.com/article/95045';records=[];sheet=Image.new('RGB',(900,750),'white')
for i in range(2,8):
    url=f'https://images.brickset.com/news/95045_Space%20{i}.jpg'
    raw=urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=30).read()
    with Image.open(BytesIO(raw)) as image:im=image.convert('RGB')
    p=dest/f'review-{i:02d}.jpg';im.save(p,quality=95) # Drop all EXIF/GPS and metadata.
    records.append(dict(id=f'review-{i:02d}',source_url=url,article=source,file=p.relative_to(area).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),role='real_photo_holdout_evaluation_only',license='Copyright Brickset; open training/republication permission not established; excluded from training and APK'))
    thumb=im.copy();thumb.thumbnail((440,225));x=((i-2)%2)*450;y=((i-2)//2)*250;sheet.paste(thumb,(x,y+22));ImageDraw.Draw(sheet).text((x+5,y+5),f'review-{i:02d}',fill='black')
sheet.save(dest/'contact.png');(area/'public-sources.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
print('Fetched six public review photographs for local holdout evaluation only; EXIF stripped; no private information submitted.')
