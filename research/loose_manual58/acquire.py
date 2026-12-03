"""Acquire and sanitize a fixed photographer's public domain 2x4 brick photograph."""
from io import BytesIO
from pathlib import Path
from urllib.request import Request,urlopen
import hashlib,json
from PIL import Image,ImageOps

HERE=Path(__file__).resolve().parent
name='Lego_2x4_brick.jpg';h=hashlib.md5(name.encode()).hexdigest();url=f'https://upload.wikimedia.org/wikipedia/commons/{h[0]}/{h[:2]}/{name}'
with urlopen(Request(url,headers={'User-Agent':'LEGO-research-local/1.0'}),timeout=35) as res:b=res.read(1_000_000)
assert len(b)==781635 and hashlib.sha1(b).hexdigest()==json.loads((HERE/'plan.json').read_text())['source_sha1']
with Image.open(BytesIO(b)) as orig:
    img=ImageOps.exif_transpose(orig).convert('RGB');img=Image.frombytes('RGB',img.size,img.tobytes());img.save(HERE/'camera.png');img.thumbnail((640,640),Image.Resampling.LANCZOS);img.save(HERE/'preview.jpg',quality=91)
assert not Image.open(HERE/'camera.png').info
print(url,hashlib.sha256((HERE/'camera.png').read_bytes()).hexdigest())
