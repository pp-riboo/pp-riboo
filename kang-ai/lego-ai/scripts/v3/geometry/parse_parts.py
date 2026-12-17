"""V3 reusable part parser, retaining V2 instance IDs and transform math."""
from pathlib import Path
import argparse
import json
import re
import numpy as np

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
    models,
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
                    models,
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

        else:
            raise ValueError(f"Unsupported reference: {reference}")

    return result


def parse_parts(path):
    models = read_mpd(Path(path))
    if not models:
        raise ValueError("MPD contains no models")
    return collect_parts(models, next(iter(models)), np.zeros(3), np.eye(3))


def main():
    from runtime_config import load_runtime
    cfg, root = load_runtime()
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, required=True)
    args = parser.parse_args()
    name = cfg["assembly_id"]
    parts = parse_parts(root / "models" / "normal" / name / f"step_{args.step:03d}.mpd")
    output = root / "assets" / "parsed_parts" / f"{name}_step_{args.step:03d}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(parts, ensure_ascii=False, indent=4), encoding="utf-8")
    print(f"Parsed {len(parts)} parts: {output}")

if __name__ == "__main__":
    main()
