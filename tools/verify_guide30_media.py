"""Verify shipped lesson media without making AI accuracy claims."""
from pathlib import Path
import imageio_ffmpeg,json,hashlib
from PIL import Image,ImageChops
root=Path(__file__).resolve().parents[1];media=root/'assets/guides/comet'
pack=json.loads((media/'guide.json').read_text(encoding='utf-8'))
manifest=json.loads((media/'manifest.json').read_text(encoding='utf-8'))
rows=[]
for s,record in zip(pack['steps'],manifest['steps']):
    for name,entry in record['files'].items():
        assert hashlib.sha256((media/name).read_bytes()).hexdigest()==entry['sha256']
        assert (media/name).read_bytes()==(root/'unity/Assets/StreamingAssets/Guide30'/name).read_bytes()
    g=imageio_ffmpeg.read_frames(str(media/s['video']),pix_fmt='rgb24')
    metadata=next(g);frames=list(g)
    assert len(frames)==60 and metadata['fps']==15 and tuple(metadata['size'])==(640,640)
    assert frames[0]!=frames[-1], 'Repair video must actually move'
    a=Image.open(media/s['normal']).convert('RGB');b=Image.open(media/s['missing']).convert('RGB')
    actual=ImageChops.difference(a,b).convert('L').point(lambda v:255 if v>8 else 0).getbbox()
    box=s['bbox'];x=box['x']*a.width;y=box['y']*a.height;r=x+box['width']*a.width;bottom=y+box['height']*a.height
    assert x<=actual[0] and y<=actual[1] and r>=actual[2] and bottom>=actual[3]
    for kind in ('normal','missing'):
        assert (media/s[kind]).read_bytes()==(root/'unity/Assets/Yaneodo/Resources/Guide30'/s[kind]).read_bytes()
    rows.append(dict(step=s['id'],frames=len(frames),fps=metadata['fps'],duration=metadata['duration'],size=metadata['size'],changed_frames=True,bbox_contains_removed_geometry=True))
(root/'docs/guide30-videos.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
print('Verified six moving videos, twelve fixture copies, hashes and error boxes.')
