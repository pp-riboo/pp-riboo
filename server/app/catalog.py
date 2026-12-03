from sqlalchemy import select
from .models import Guide, Step
from pathlib import Path
import json


def seed_catalog(db):
    """Technical fixture plus four unselected slots; never invent production works."""
    for folder,gid in [('comet','lego-21340-comet'),('car33','lego-31040-car')]:
        pack_path = Path(__file__).resolve().parents[2] / f'assets/guides/{folder}/guide.json'
        if pack_path.exists() and db.get(Guide, gid) is None:
            pack = json.loads(pack_path.read_text(encoding='utf-8'))
            db.add(Guide(id=pack['id'],title=pack['title'],category='lego',product_number=pack['product_number'],content_status='ready',content_version=pack['content_version']))
            db.flush()
            for s in pack['steps']:
                db.add(Step(id=s['id'],guide_id=pack['id'],index=s['index'],title=s['title'],instruction=s['instruction'],normal_image_url=f'/v1/guide-media/{folder}/'+s['normal'],video_url=f'/v1/guide-media/{folder}/'+s['video'],model_key=s['model_key'],animation_key='assemble'))
    if db.get(Guide, "demo-fold") is None:
        db.add(Guide(id="demo-fold", title="기술 연결 테스트 · 종이 접기 동작", category="origami",
                     product_number=None, content_status="technical_demo", content_version="demo-1"))
        db.flush()
        db.add_all([
            Step(id="fold-01", guide_id="demo-fold", index=1, title="종이 펴기",
                 instruction="기술 테스트입니다. 종이를 촬영판 위에 펼칩니다. 실제 작품이나 학습 데이터가 아닙니다.",
                 normal_image_url=None, video_url=None, model_key="demo-fold", animation_key="unfold"),
            Step(id="fold-02", guide_id="demo-fold", index=2, title="중앙선을 따라 접기",
                 instruction="두 모서리를 맞추며 중앙선을 따라 접는 동작을 확인합니다. 실제 작품 선정은 미정입니다.",
                 normal_image_url=None, video_url=None, model_key="demo-fold", animation_key="fold"),
        ])
    for category in ("origami", "lego"):
        for number in (1, 2):
            gid = f"planned-{category}-{number}"
            if db.get(Guide, gid) is None:
                label = "종이접기" if category == "origami" else "레고"
                db.add(Guide(id=gid, title=f"{label} {number} · 팀 선정 대기", category=category,
                             product_number=None, content_status="planned", content_version="pending"))
    db.commit()


def guide_steps(db, guide_id):
    return list(db.scalars(select(Step).where(Step.guide_id == guide_id).order_by(Step.index)))


def guide_dict(db, guide, detailed=False):
    steps = guide_steps(db, guide.id)
    result = {k: getattr(guide, k) for k in ("id", "title", "category", "product_number", "content_status", "content_version")}
    result["step_count"] = len(steps)
    if detailed:
        result["steps"] = [{k: getattr(s, k) for k in (
            "id", "index", "title", "instruction", "normal_image_url", "video_url", "model_key", "animation_key"
        )} for s in steps]
    return result
