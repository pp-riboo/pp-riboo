"""Preview contract: ranked loose parts cannot turn into an assembly decision."""
from io import BytesIO
import os
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
import pytest
from app.config import Settings
from app.main import create_app


def post(client, data, product="31146"):
    return client.post("/v1/guide-parts/loose",data={"product_number":product},
                       files={"image":("piece.jpg",data,"image/jpeg")})


def jpeg(image):
    buf=BytesIO()
    image.convert("RGB").save(buf,"JPEG",quality=94)
    return buf.getvalue()


def test_unavailable_and_wrong_product(tmp_path,monkeypatch):
    data=jpeg(Image.new("RGB",(96,96),"white"))
    monkeypatch.setenv("RIBOO_31146_RANKER_DIR",str(tmp_path/"missing"))
    with TestClient(create_app(Settings("sqlite://",tmp_path,enable_guide_assist=True))) as client:
        assert post(client,data,"31040").status_code==422
        assert post(client,data).status_code==503
        assert post(client,b"invalid jpeg").status_code==422


@pytest.mark.skipif(not os.getenv("RIBOO_TEST_PUBLIC_PART"),reason="local model and public test photo required")
def test_real_worker_http(tmp_path):
    with Image.open(Path(os.environ["RIBOO_TEST_PUBLIC_PART"])) as image:
        data=jpeg(image)
    with TestClient(create_app(Settings("sqlite://",tmp_path,enable_guide_assist=True))) as client:
        for raw,expected in ((data,"candidates"),(jpeg(Image.new("RGB",(144,144),"white")),"uncertain")):
            response=post(client,raw)
            assert response.status_code==200,response.text
            body=response.json()
            assert body["status"]==expected and body["scope"]=="isolated_part"
            assert body["can_advance"] is False and "correction" not in body and "bbox" not in body
            ids=body["candidate_ids"]+body["next_ids"]+body["alternative_ids"]
            assert len(ids)==len(set(ids))
            assert len(body["candidate_ids"])==(3 if expected=="candidates" else 0)
            assert not list(tmp_path.glob("guide39-*"))
