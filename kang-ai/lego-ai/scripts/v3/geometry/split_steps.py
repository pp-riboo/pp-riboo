from pathlib import Path
import re

# 프로젝트 경로
# V3: immutable per-assembly settings, supplied by the geometry runner.
import sys as _v3_sys
_v3_sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime_config import load_runtime
CFG, ROOT = load_runtime()
ASSEMBLY_ID = CFG["assembly_id"]
PRODUCT_ID = CFG["product_id"]

INPUT = ROOT / "input.mpd"
OUTPUT = ROOT / "models" / "normal" / ASSEMBLY_ID

TARGET = CFG["target"]

OUTPUT.mkdir(parents=True, exist_ok=True)

# MPD 파일 읽기
lines = INPUT.read_text(encoding="utf-8-sig").splitlines()

# FILE 명령어를 기준으로 하위 모델 분리
models = {}
current = None

for line in lines:
    match = re.match(r"^0\s+FILE\s+(.+)$",
                     line.strip(), re.I)

    if match:
        current = match.group(1).strip()
        models[current] = [line]

    elif line.strip().upper() == "0 NOFILE":
        current = None

    elif current is not None:
        models[current].append(line)

print("발견된 모델 수:", len(models))

# 트럭 모델 선택
target = next(
    (name for name in models
     if name.lower() == TARGET.lower()),
    None
)

if target is None:
    print("대상 모델을 찾지 못했습니다.")
    print("사용 가능한 모델:", list(models))
    raise SystemExit(1)

# 누적 조립 단계 생성
steps = []
accumulated = []
has_new_parts = False

for line in models[target][1:]:
    if re.match(
        r"^0\s+(STEP|ROTSTEP)(\s|$)",
        line.strip(), re.I
    ):
        if has_new_parts:
            steps.append(accumulated.copy())
            has_new_parts = False
    else:
        accumulated.append(line)

        if re.match(r"^1\s", line.strip()):
            has_new_parts = True

# 마지막 STEP 이후 부품 포함
if has_new_parts:
    steps.append(accumulated.copy())

# 단계별 MPD 파일 저장
for index, step_lines in enumerate(steps, start=1):

    content = [f"0 FILE {target}"]
    content.extend(step_lines)
    content.append("0 NOFILE")

    # 기존 하위 모델 및 내장 부품 유지
    for name, model_lines in models.items():
        if name != target:
            content.extend(model_lines)
            content.append("0 NOFILE")

    output_file = OUTPUT / f"step_{index:03d}.mpd"

    output_file.write_text(
        "\n".join(content) + "\n",
        encoding="utf-8"
    )

    print(f"생성 완료: {output_file.name}")

print(f"\n총 {len(steps)}개 단계 생성 완료")