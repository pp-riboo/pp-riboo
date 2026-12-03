"""Send an image or a real video clip to the matching, explicitly selected task."""
import argparse
import json
import mimetypes
from pathlib import Path
import urllib.error
import urllib.request
from uuid import uuid4


def main():
    parser = argparse.ArgumentParser(description="사진 진행도 또는 실제 짧은 영상의 연구 모델 실행. 조립 승인 아님.")
    parser.add_argument("--task", choices=["progress", "video-errors"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--context", help="영상 모델의 작업/절차 ID; auxiliary-models 목록 참조")
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key", default="")
    args = parser.parse_args()
    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    base = args.server.rstrip("/")
    with urllib.request.urlopen(urllib.request.Request(base + "/v1/research/auxiliary-models", headers=headers), timeout=30) as r:
        catalog = json.load(r)
    model = next((m for m in catalog["items"] if m["id"] == args.model), None)
    if model is None:
        parser.error("모델이 없거나 비활성화되었습니다. -ResearchModels와 실제 학습 산출물을 확인하세요.")
    expected_task = "relative_progress" if args.task == "progress" else "clip_error_classification"
    if model["task_kind"] != expected_task:
        parser.error("모델의 학습 작업과 요청한 --task가 다릅니다.")
    if args.task == "video-errors" and args.context not in model["context_ids"]:
        parser.error("--context에는 모델 목록의 작업/절차 ID가 필요합니다: " + ", ".join(model["context_ids"]))
    limit = (8 if args.task == "progress" else 64) * 1024 * 1024
    if args.input.stat().st_size > limit:
        parser.error(f"입력은 {limit // (1024 * 1024)} MiB 이하여야 합니다.")
    fields = {"model_id": model["id"], "declared_domain": model["domain"]}
    if args.task == "video-errors":
        fields["context_id"] = args.context
    boundary = "Yaneodo" + uuid4().hex
    body = bytearray()
    for key, value in fields.items():
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode())
    field = "image" if args.task == "progress" else "video"
    mime = mimetypes.guess_type(args.input.name)[0] or "application/octet-stream"
    body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="input"\r\nContent-Type: {mime}\r\n\r\n'.encode())
    body.extend(args.input.read_bytes())
    body.extend(f'\r\n--{boundary}--\r\n'.encode())
    headers["Content-Type"] = "multipart/form-data; boundary=" + boundary
    request = urllib.request.Request(base + "/v1/research/" + args.task, data=bytes(body), headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            print(json.dumps(json.load(response), ensure_ascii=False, indent=2))
    except urllib.error.HTTPError as exc:
        parser.exit(1, exc.read().decode() + "\n")


if __name__ == "__main__":
    main()
