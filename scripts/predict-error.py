"""Upload a chosen local photo to an explicitly selected research model."""
import argparse
import json
import mimetypes
from pathlib import Path
import urllib.error
import urllib.request
from uuid import uuid4


def main():
    p = argparse.ArgumentParser(description="공개 데이터 범위의 실제 연구 모델 추론. 조립 승인 기능이 아닙니다.")
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--state", help="모델 목록의 expected_state_id; 필요 모델에만 지정")
    p.add_argument("--server", default="http://127.0.0.1:8000")
    p.add_argument("--api-key", default="")
    args = p.parse_args()
    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    base = args.server.rstrip("/")
    with urllib.request.urlopen(urllib.request.Request(base + "/v1/research/models", headers=headers), timeout=30) as r:
        catalog = json.load(r)
    model = next((x for x in catalog["items"] if x["id"] == args.model), None)
    if model is None:
        p.error("모델이 없거나 비활성화되어 있습니다. 서버 -ResearchModels 및 학습 산출물을 확인하세요.")
    if model["expected_state_ids"] and args.state not in model["expected_state_ids"]:
        p.error("--state에는 다음 중 하나가 필요합니다: " + ", ".join(model["expected_state_ids"]))
    data = args.image.read_bytes()
    if len(data) > 8 * 1024 * 1024:
        p.error("사진은 8MiB 이하여야 합니다.")
    boundary = "Yaneodo" + uuid4().hex
    fields = {"model_id": args.model, "declared_domain": model["domain"]}
    if args.state:
        fields["expected_state_id"] = args.state
    body = bytearray()
    for key, value in fields.items():
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode())
    mime = mimetypes.guess_type(args.image.name)[0] or "application/octet-stream"
    body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="photo"\r\nContent-Type: {mime}\r\n\r\n'.encode())
    body.extend(data)
    body.extend(f'\r\n--{boundary}--\r\n'.encode())
    headers["Content-Type"] = "multipart/form-data; boundary=" + boundary
    request = urllib.request.Request(base + "/v1/research/assembly-errors", data=bytes(body), headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            print(json.dumps(json.load(response), ensure_ascii=False, indent=2))
    except urllib.error.HTTPError as exc:
        p.exit(1, exc.read().decode() + "\n")


if __name__ == "__main__":
    main()
