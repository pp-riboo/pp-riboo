"""Ship two declared development views for emulator plumbing, not test accuracy."""
from pathlib import Path
import shutil,json,hashlib
root=Path(__file__).resolve().parents[1];area=root/'research/comet_v31';dest=root/'unity/Assets/StreamingAssets/Guide31';dest.mkdir(exist_ok=True)
rows=[]
for step in range(1,7):
    for view,number in enumerate((8,14)):
        for kind,src_kind in [('normal','normal'),('missing','target')]:
            src=area/f'renders/dev-s{step}-v{number:02d}-{src_kind}.png';name=f'step-{step:02d}-{kind}-{view}.png';shutil.copy2(src,dest/name)
            rows.append(dict(name=name,source=src.relative_to(root).as_posix(),sha256=hashlib.sha256(src.read_bytes()).hexdigest(),origin='synthetic_development_input',usage='AI integration smoke test; excluded from independent accuracy count'))
(area/'emulator-inputs.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
print('Packaged 24 synthetic inputs. Client declares origin; no answer/part label is sent to predictor.')
