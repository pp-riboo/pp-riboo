"""Package deterministic OMR fixtures and local repair videos. No real AI labels."""
from pathlib import Path
import hashlib,json,subprocess,shutil
import imageio_ffmpeg
from PIL import Image,ImageChops,ImageDraw

root=Path(__file__).resolve().parents[1]
media=root/'assets/guides/comet'
pack=json.loads((media/'guide.json').read_text(encoding='utf-8'))
resource=root/'unity/Assets/Yaneodo/Resources/Guide30'
stream=root/'unity/Assets/StreamingAssets/Guide30'
stream.mkdir(parents=True,exist_ok=True)
manifest={'source':'LDraw OMR 21340; authored six-step lesson','kind':'synthetic_fixture_not_ai','steps':[]}
sheet=Image.new('RGB',(640,6*180),'white')
for i,s in enumerate(pack['steps']):
    normal=Image.open(media/s['normal']).convert('RGB')
    missing=Image.open(media/s['missing']).convert('RGB')
    diff=ImageChops.difference(normal,missing).convert('L').point(lambda v:255 if v>8 else 0)
    bounds=diff.getbbox()
    assert bounds, s['id']
    x,y,r,b=bounds; pad=7; w,h=normal.size
    x=max(0,x-pad);y=max(0,y-pad);r=min(w,r+pad);b=min(h,b+pad)
    s['bbox']={'x':x/w,'y':y/h,'width':(r-x)/w,'height':(b-y)/h}
    video=media/s['video']
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-framerate','15',
         '-i',str(root/f'tmp/guide30-frames/step-{i+1:02d}/%03d.png'),'-c:v','libx264','-profile:v','baseline',
         '-pix_fmt','yuv420p','-crf','20','-movflags','+faststart','-an','-map_metadata','-1',str(video)]
    subprocess.run(cmd,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    for k in ('normal','missing'):
        shutil.copy2(media/s[k],resource/s[k]);shutil.copy2(media/s[k],stream/s[k])
    shutil.copy2(video,stream/s['video'])
    record={'id':s['id'],'bbox':s['bbox'],'files':{}}
    for k in ('normal','missing','video'):
        p=media/s[k];record['files'][s[k]]={'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    manifest['steps'].append(record)
    for j,im in enumerate((normal,missing)):
        im.thumbnail((300,160));sheet.paste(im,(j*320,i*180+20))
    ImageDraw.Draw(sheet).text((8,i*180+3),f"Step {i+1}: normal (left), missing (right)",fill='black')
for target in (media/'guide.json',resource/'guide.json'):
    target.write_text(json.dumps(pack,ensure_ascii=False,indent=2),encoding='utf-8')
(media/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
preview=root/'docs/previews/guide30';preview.mkdir(parents=True,exist_ok=True)
sheet.save(preview/'generated-pairs.png')
print('Packaged 12 generated PNG fixtures and 6 four-second repair videos; actual pixel-difference boxes.')
