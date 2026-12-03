"""Package actual car development inputs and authored correction videos."""
from pathlib import Path
import subprocess,shutil,json
import imageio_ffmpeg
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'unity/Assets/StreamingAssets/Car33';out.mkdir(parents=True,exist_ok=True)
media=ROOT/'assets/guides/car33';ff=imageio_ffmpeg.get_ffmpeg_exe()
for n in range(1,22):
 for view,source in enumerate((5,9)):
  for target,kind in [('normal','normal'),('missing','target')]:
   shutil.copy2(ROOT/f'research/car_v33/renders/dev-s{n}-v{source:02d}-{kind}.png',out/f'step-{n:02d}-{target}-{view}.png')
 for kind in ('normal','missing'):
  shutil.copy2(ROOT/f'unity/Assets/Yaneodo/Resources/Car33/step-{n:02d}-{kind}.png',media/f'step-{n:02d}-{kind}.png')
 subprocess.run([ff,'-hide_banner','-loglevel','error','-y','-framerate','24','-i',str(ROOT/f'tmp/car33-motion/{n:02d}/%04d.png'),'-c:v','libx264','-profile:v','baseline','-pix_fmt','yuv420p','-crf','18','-movflags','+faststart','-map_metadata','-1','-an',str(out/f'step-{n:02d}-repair.mp4')],check=True,creationflags=subprocess.CREATE_NO_WINDOW)
 shutil.copy2(out/f'step-{n:02d}-repair.mp4',media/f'step-{n:02d}-repair.mp4')
print('Packaged 21 motion videos and 84 development input images; no test inputs used')
