"""Generated-image fixture matcher; not AI and never real approval.
Client-supplied pass scenarios cannot override the photograph.
"""
from pathlib import Path
from io import BytesIO
from functools import lru_cache
import json
from PIL import Image, ImageChops, ImageStat
from .inference import Analysis
ROOT=Path(__file__).resolve().parents[2]/'assets/guides/comet'
def pixels(raw):
    with Image.open(BytesIO(raw)) as im:return im.convert('RGB').resize((160,160))
@lru_cache(maxsize=1)
def templates():
    pack=json.loads((ROOT/'guide.json').read_text(encoding='utf-8'));items=[]
    for s in pack['steps']:
        for kind in ('normal','missing'):items.append((s,kind,pixels((ROOT/s[kind]).read_bytes())))
    return items
class CometFixtureAnalyzer:
    def analyze(self,image,step_id,steps):
        q=pixels(image);choices=[]
        for s,kind,t in templates():
            if step_id and s['id']!=step_id:continue
            stats=ImageStat.Stat(ImageChops.difference(q,t))
            choices.append((sum(v*v for v in stats.rms)/(3*255*255),s,kind))
        choices.sort(key=lambda x:x[0]);best=choices[0] if choices else None
        if best is None or best[0]>.0003 or (len(choices)>1 and choices[1][0]-best[0]<.000005):
            return Analysis(source='fixture',status='uncertain',step_id=step_id,reason='샘플 사진과 일치하지 않아 확인할 수 없어요. 준비된 생성 이미지에만 동작하며 AI 판정이 아닙니다.')
        _,s,kind=best
        if kind=='normal':return Analysis(source='fixture',status='passed',step_id=s['id'],reason='정상 생성 샘플을 확인했어요. 체험 단계만 진행하며 실제 조립 승인으로 기록하지 않습니다.')
        return Analysis(source='fixture',status='needs_correction',step_id=s['id'],reason='누락 생성 샘플을 확인했어요. 표시된 부품의 수정 안내를 따라가세요. AI 판정은 아닙니다.',issues=[dict(code='sample_missing_part',message='이 부품을 더해 주세요',bbox=s['bbox'],normal_image_url='/v1/guide-media/comet/'+s['normal'],correction_text=s['repair'],model_key=s['model_key'],animation_key='repair',part_ids=s['part_ids'])])
