
from pathlib import Path
import argparse
import json
import re
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument("--step", type=int, default=29)
args = parser.parse_args()

INPUT = (
    ROOT / "models" / "normal" / "truck"
    / f"step_{args.step:03d}.mpd"
)

OUTPUT = ROOT / "assets" / "parsed_parts"
OUTPUT.mkdir(parents=True, exist_ok=True)


def normalize(name):
    return name.replace("\\", "/").strip().lower()


# 1. MPD 내부 모델 분리
def read_mpd(path):

    models = {}
    current = None

    lines = path.read_text(
        encoding="utf-8-sig"
    ).splitlines()

    for line in lines:

        match = re.match(
            r"^0\s+FILE\s+(.+)$",
            line.strip(),
            re.I
        )

        if match:
            current = normalize(match.group(1))
            models[current] = []

        elif line.strip().upper() == "0 NOFILE":
            current = None

        elif current is not None:
            models[current].append(line)

    return models


models = read_mpd(INPUT)


# 2. 부품 배치 명령어 분석
def parse_type1(line):

    tokens = line.strip().split(maxsplit=14)

    if len(tokens) != 15 or tokens[0] != "1":
        return None

    color = tokens[1]

    position = np.array(
        tokens[2:5],
        dtype=float
    )

    matrix = np.array(
        tokens[5:14],
        dtype=float
    ).reshape(3, 3)

    reference = normalize(tokens[14])

    return color, position, matrix, reference


# 3. 하위 모델 재귀 탐색 및 좌표 계산
def collect_parts(
    model_name,
    parent_position,
    parent_matrix,
    parent_color="16",
    instance_path="root",
    ancestors=()
):

    if model_name in ancestors:
        raise ValueError("순환 모델 참조 발견")

    result = []
    reference_index = 0

    for line in models[model_name]:

        parsed = parse_type1(line)

        if parsed is None:
            continue

        reference_index += 1

        color, position, matrix, reference = parsed

        # 부모 모델 색상 상속
        if color == "16":
            color = parent_color

        # 절대 위치 및 변환 행렬 계산
        world_position = (
            parent_matrix @ position
            + parent_position
        )

        world_matrix = parent_matrix @ matrix

        # 부품별 고유 인스턴스 경로
        path = (
            f"{instance_path}/{reference_index:03d}"
        )

        # 조립용 하위 모델 재귀 탐색
        if reference.endswith((".ldr", ".mpd")):

            if reference not in models:
                raise ValueError(
                    f"하위 모델 누락: {reference}"
                )

            result.extend(
                collect_parts(
                    reference,
                    world_position,
                    world_matrix,
                    color,
                    path,
                    ancestors + (model_name,)
                )
            )

        # 개별 레고 부품 저장
        elif reference.endswith(".dat"):

            result.append({
                "instance_id": path,
                "part_id": reference,
                "color": color,
                "source_model": model_name,
                "source_ref_index": reference_index,
                "position": world_position.tolist(),
                "matrix": world_matrix.tolist()
            })

    return result


# 4. 트럭 최상위 모델 분석
target = next(iter(models))

parts = collect_parts(
    target,
    parent_position=np.zeros(3),
    parent_matrix=np.eye(3)
)


# 5. 분석 결과 출력
print(f"\n분석 대상: {INPUT.name}")
print(f"전체 부품 수: {len(parts)}")
print("-" * 70)

for part in parts:

    print(
        f"{part['instance_id']:20} "
        f"{part['part_id']:15} "
        f"color={part['color']:3} "
        f"pos={part['position']}"
    )


# 6. JSON 저장
output_file = (
    OUTPUT / f"truck_step_{args.step:03d}.json"
)

output_file.write_text(
    json.dumps(
        parts,
        indent=4,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("-" * 70)
print(f"저장 완료: {output_file}")
