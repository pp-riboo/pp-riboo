"""Run real API, render and recheck round trips using only public checkout data."""
import os
import sys
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from fastapi.testclient import TestClient
from PIL import Image

HERE=Path(__file__).resolve().parent


def verify():
    with TemporaryDirectory() as tmp:
        os.environ.update(DATA_DIR=tmp,DATABASE_URL="sqlite://",APP_ENV="test",
                          ENABLE_GUIDE_ASSIST="true",PHOTO_PYTHON=sys.executable)
        from team_demo import app
        with TestClient(app) as client:
            assert client.get("/").is_success
            def analyze(step,raw):
                r=client.post("/v1/guide-assist",data={"model_key":f"truck31146-step-{step}",
                              "input_origin":"diagnostic_synthetic"},files={"image":("frame.jpg",raw,"image/jpeg")})
                r.raise_for_status()
                out=r.json()
                assert out.get("reference_source")=="public_ldraw_render" and out["can_advance"] is False
                return out
            for step,state,motion in ((11,"missing","assemble"),(11,"misplaced","seat-long-plate"),(40,"missing","assemble")):
                raw=client.get(f"/team/sample/{step}/{state}").content
                out=analyze(step,raw)
                assert out["category"]==state and out["bbox"],out
                c=out["correction"]
                assert c["animation_key"]==motion
                r=client.get(f"/team/repair/{c['model_key']}/{motion}")
                r.raise_for_status()
                with Image.open(BytesIO(r.content)) as im:
                    first=im.convert("RGB").tobytes()
                    assert im.n_frames>=10
                    im.seek(im.n_frames-1)
                    assert im.convert("RGB").tobytes()!=first
                corrected=analyze(step,client.get(f"/team/sample/{step}/normal").content)
                assert corrected["category"]=="normal" and corrected["correction"] is None
                print(step,state,"->",motion,"-> normal")
            empty=BytesIO()
            Image.new("RGB",(320,240),"white").save(empty,"JPEG")
            for step in (11,40): assert analyze(step,empty.getvalue())["category"]=="uncertain"
            print("blank -> uncertain (both steps)")


if __name__=="__main__":
    verify()
