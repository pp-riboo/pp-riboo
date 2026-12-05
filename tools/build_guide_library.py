"""Export the app's public LEGO instruction text as a read-only guide library."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESOURCES = ROOT / "unity/Assets/Yaneodo/Resources"
OUTPUT = ROOT / "infra/guide-site/v1/guide-library.json"


def read(name):
    return json.loads((RESOURCES / name).read_text(encoding="utf-8"))


def build():
    books = []
    for path in ("Car33/guide.json", "Guide30/guide.json"):
        guide = read(path)
        books.append({"product": guide["product_number"], "steps": [
            {"id": step["id"], "instruction": step["instruction"]} for step in guide["steps"]
        ]})
    truck = read("Truck31146/instruction-index.json")
    steps = []
    for step in truck["steps"]:
        text = step.get("instruction") or (
            f"공식 설명서 {step['pdf_pages'][0]}쪽에서 {step['manual_step']}번 그림을 찾아 "
            "새로 추가하는 부품의 위치와 방향을 맞춰 주세요."
        )
        steps.append({"id": step["id"], "instruction": text})
    books.append({"product": truck["product_number"], "steps": steps})
    return {"schema": 1, "books": books}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = json.dumps(build(), ensure_ascii=False, indent=2) + "\n"
    if args.check:
        if OUTPUT.read_text(encoding="utf-8") != content:
            raise SystemExit("Exported guide library differs from the app data.")
    else:
        OUTPUT.parent.mkdir(exist_ok=True, parents=True)
        OUTPUT.write_text(content, encoding="utf-8")
