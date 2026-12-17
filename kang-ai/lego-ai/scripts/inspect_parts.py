from pathlib import Path
from collections import Counter
import argparse
import re
import json

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument("--step", type=int, default=29)
args = parser.parse_args()

MPD = (
    ROOT / "models" / "normal" / "truck"
    / f"step_{args.step:03d}.mpd"
)

SHADOW = ROOT / "assets" / "shadow"

if not (SHADOW / "parts").is_dir():
    raise FileNotFoundError("Shadow Library 경로를 확인하세요.")

if not MPD.is_file():
    raise FileNotFoundError(MPD)


def normalize(name):
    return name.replace("\\", "/").strip().lower()


# 1. MPD 내부 모델 분리
models = {}
current = None

for line in MPD.read_text(
    encoding="utf-8-sig"
).splitlines():

    match = re.match(
        r"^0\s+FILE\s+(.+)$",
        line.strip(), re.I
    )

    if match:
        current = normalize(match.group(1))
        models[current] = []

    elif line.strip().upper() == "0 NOFILE":
        current = None

    elif current is not None:
        models[current].append(line)


# 2. 하위 모델을 포함한 개별 부품 탐색
def collect_parts(model_name, ancestors=()):

    if model_name in ancestors:
        raise ValueError("순환 모델 참조 발견")

    result = []

    for line in models[model_name]:

        tokens = line.strip().split(maxsplit=14)

        if len(tokens) != 15 or tokens[0] != "1":
            continue

        reference = normalize(tokens[14])

        # 조립용 하위 모델인 경우
        if reference.endswith((".ldr", ".mpd")):

            if reference not in models:
                raise ValueError(
                    f"하위 모델 누락: {reference}"
                )

            result.extend(
                collect_parts(
                    reference,
                    ancestors + (model_name,)
                )
            )

        # 개별 레고 부품인 경우
        elif reference.endswith(".dat"):
            result.append(reference)

    return result


target = next(iter(models))
parts = collect_parts(target)

part_counts = Counter(parts)


# 3. Shadow Library 파일 목록 구축
shadow_index = {}

for path in (SHADOW / "parts").rglob("*"):
    if path.is_file() and path.suffix.lower() == ".dat":
        key = normalize(
            str(path.relative_to(SHADOW / "parts"))
        )
        shadow_index[key] = path


# 4. 부품별 Shadow 정보 확인
results = []

for part_id, count in sorted(part_counts.items()):

    shadow_file = shadow_index.get(part_id)
    commands = []

    if shadow_file:
        text = shadow_file.read_text(
            encoding="utf-8-sig",
            errors="replace"
        )

        commands = re.findall(
            r"0\s+!LDCAD\s+(SNAP_[A-Z_]+)",
            text,
            re.I
        )

    results.append({
        "part_id": part_id,
        "count": count,
        "shadow_exists": shadow_file is not None,
        "snap_commands": dict(Counter(commands))
    })


# 5. 분석 결과 출력
print(f"\n분석 대상: {MPD.name}")
print(f"전체 부품 수: {len(parts)}")
print(f"부품 종류 수: {len(part_counts)}")
print("-" * 50)

for item in results:

    status = "FOUND" if item["shadow_exists"] else "MISSING"

    print(
        f"{item['part_id']:18} "
        f"x{item['count']:<3} "
        f"{status:8} "
        f"{item['snap_commands']}"
    )


found = sum(
    item["shadow_exists"]
    for item in results
)

print("-" * 50)
print(f"Shadow 파일 존재: {found}/{len(results)}")

if results:
    print(
        f"직접 파일 확보율: "
        f"{found / len(results) * 100:.1f}%"
    )


# 6. JSON 저장
OUTPUT = ROOT / "assets" / "part_analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)

output_file = OUTPUT / f"truck_step_{args.step:03d}.json"

output_file.write_text(
    json.dumps(results, indent=4),
    encoding="utf-8"
)

print(f"\n분석 결과 저장: {output_file}")