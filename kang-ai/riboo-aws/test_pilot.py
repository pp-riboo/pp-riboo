import io
import secrets
from pathlib import Path

import boto3
import pytest
from botocore.stub import Stubber
from fastapi.testclient import TestClient

import publish
import service

RAW = Path(__file__).with_name("guide-library.json").read_bytes()


def test_routes():
    key = secrets.token_urlsafe(40)
    client = TestClient(service.create_app(RAW, key))
    assert client.get("/v1/guide-library.json").content == RAW
    assert client.head("/v1/guide-library.json").status_code == 200
    assert client.post("/v1/guide-library.json").status_code == 405
    assert client.post("/v1/inspections").status_code == 404
    assert client.get("/v1/products").status_code == 401
    assert client.get("/v1/products", headers={"X-API-Key":"invalid"}).status_code == 401
    books = client.get("/v1/products", headers={"X-API-Key":key}).json()
    assert {b["product"]: b["steps"] for b in books} == service.COUNTS


def test_integrity():
    assert len(set(service.rows(service.validate(RAW)))) == 123
    with pytest.raises(ValueError):
        service.validate(RAW + b" ")
    with pytest.raises(ValueError):
        service.create_app(RAW, "short")


@pytest.mark.parametrize("exists", [True, False])
def test_s3(exists):
    client = boto3.client("s3", region_name=service.REGION, aws_access_key_id="stub",
                          aws_secret_access_key="stub")
    obj = dict(Bucket="test-riboo", ExpectedBucketOwner="000000000000", Key=service.KEY)
    put = dict(**obj, Body=RAW, ContentType="application/json", ServerSideEncryption="AES256",
               IfNoneMatch="*")
    with Stubber(client) as stub:
        if exists:
            stub.add_client_error("put_object", "PreconditionFailed", http_status_code=412,
                                  expected_params=put)
        else:
            stub.add_response("put_object", {}, put)
        stub.add_response("get_object", {"Body":io.BytesIO(RAW)}, obj)
        publish.upload(client, obj, RAW)
        stub.assert_no_pending_responses()


def test_bad_db(monkeypatch):
    from unittest.mock import MagicMock
    monkeypatch.setattr(service, "settings", lambda: {})
    monkeypatch.setattr(service, "storage", lambda cfg: (None, None))
    monkeypatch.setattr(service, "fetch", lambda *_: RAW)
    monkeypatch.setattr(service, "db", MagicMock())
    with pytest.raises(RuntimeError, match="RDS"):
        service.production()
