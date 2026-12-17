
import bpy
import argparse
import sys
import json
import re

from pathlib import Path
from mathutils import Matrix, Vector


# ==========================================
# 1. 실행 인수
# ==========================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--parts",
    type=Path,
    required=True
)

parser.add_argument(
    "--label",
    type=Path,
    default=None
)

parser.add_argument(
    "--output",
    type=Path,
    default=None
)

argv = sys.argv
argv = argv[argv.index("--") + 1:] if "--" in argv else []

args = parser.parse_args(argv)


# ==========================================
# 2. 좌표 변환 설정
# ==========================================

SCALE = 0.0004

POSITION_TOL = 0.000001
ROTATION_TOL = 0.0001

C = Matrix((
    (1,  0,  0),
    (0,  0,  1),
    (0, -1,  0)
))


def normalize(name):
    return name.replace("\\", "/").strip().lower()


def convert_position(position):
    return SCALE * (C @ Vector(position))


def convert_rotation(matrix):
    return C @ Matrix(matrix)


def rotation_error(a, b):
    return max(
        abs(a[i][j] - b[i][j])
        for i in range(3)
        for j in range(3)
    )


# ==========================================
# 3. 정상 부품 정보 불러오기
# ==========================================

parts = json.loads(
    args.parts.read_text(encoding="utf-8")
)

step_match = re.search(
    r"step_(\d+)",
    args.parts.stem
)

if not step_match:
    raise RuntimeError("JSON 파일에서 단계 확인 실패")

target_step = int(step_match.group(1))

print("\n===== INSTANCE MATCHING =====")

print(f"정상 부품 수: {len(parts)}")
print(f"대상 단계: {target_step}")

ids = [p["instance_id"] for p in parts]

if len(ids) != len(set(ids)):
    raise RuntimeError("정상 JSON에 중복 instance_id 존재")


# ==========================================
# 4. 오류 라벨 적용
# ==========================================

label = None
error_type = "normal"
error_instance_id = None

if args.label is not None:

    label = json.loads(
        args.label.read_text(encoding="utf-8")
    )

    error_type = label["error_type"]
    error_instance_id = label["instance_id"]

    if int(label["target_step"]) != target_step:
        raise RuntimeError("정상 JSON과 오류 단계 불일치")

    if error_type not in {
        "missing",
        "wrong_position",
        "wrong_rotation"
    }:
        raise RuntimeError(
            f"지원하지 않는 오류: {error_type}"
        )

    targets = [
        p for p in parts
        if p["instance_id"] == error_instance_id
    ]

    if len(targets) != 1:
        raise RuntimeError(
            f"오류 부품 식별 실패: {error_instance_id}"
        )

    target = targets[0]

    if normalize(target["part_id"]) != normalize(label["part_id"]):
        raise RuntimeError("오류 라벨의 part_id 불일치")

    if str(target["color"]) != str(label["color"]):
        raise RuntimeError("오류 라벨의 color 불일치")

    original = label["original_transform"]

    original_position_error = (
        Vector(target["position"])
        - Vector(original["position"])
    ).length

    original_rotation_error = rotation_error(
        Matrix(target["matrix"]),
        Matrix(original["matrix"])
    )

    if (
        original_position_error > 0.00001
        or original_rotation_error > 0.00001
    ):
        raise RuntimeError("오류 라벨의 정상 변환 정보 불일치")

    if error_type == "missing":

        parts = [
            p for p in parts
            if p["instance_id"] != error_instance_id
        ]

    else:

        modified = label["modified_transform"]

        target["position"] = modified["position"]
        target["matrix"] = modified["matrix"]

print(f"오류 유형: {error_type}")
print(f"오류 부품: {error_instance_id}")
print(f"예상 부품 수: {len(parts)}")


# ==========================================
# 5. Blender 메시 객체 확인
# ==========================================

mesh_objects = [
    obj for obj in bpy.context.scene.objects
    if obj.type == "MESH"
    and len(obj.data.vertices) > 0
]

print(f"Blender 메시 객체 수: {len(mesh_objects)}")

if len(parts) != len(mesh_objects):

    raise RuntimeError(
        f"부품 수 불일치: "
        f"expected={len(parts)}, "
        f"actual={len(mesh_objects)}"
    )


# ==========================================
# 6. Blender 객체 정보 추출
# ==========================================

def get_object_info(obj):

    mesh_name = obj.data.name

    # 예시: Mesh_91988.dat_71
    match = re.fullmatch(
        r"Mesh_(.+\.dat)_([^\.]+)(?:\.\d+)?",
        mesh_name,
        re.I
    )

    if not match:
        raise RuntimeError(
            f"메시 이름 분석 실패: {mesh_name}"
        )

    part_id = normalize(match.group(1))
    color = match.group(2)

    return {
        "object": obj,
        "part_id": part_id,
        "color": color,
        "position": obj.matrix_world.translation.copy(),
        "rotation": obj.matrix_world.to_3x3()
    }


objects = [
    get_object_info(obj)
    for obj in mesh_objects
]


# ==========================================
# 7. 부품별 일대일 매칭
# ==========================================

matches = []
failed = []

for part in parts:

    instance_id = part["instance_id"]

    expected_part_id = normalize(
        part["part_id"]
    )

    expected_color = str(
        part["color"]
    )

    expected_position = convert_position(
        part["position"]
    )

    expected_rotation = convert_rotation(
        part["matrix"]
    )

    candidates = []
    diagnostics = []

    for info in objects:

        # 부품 번호 검사
        if info["part_id"] != expected_part_id:
            continue

        # 색상 검사
        if info["color"] != expected_color:
            continue

        # 위치 오차
        pos_error = (
            info["position"] - expected_position
        ).length

        # 회전 행렬 오차
        rot_error = rotation_error(
            info["rotation"],
            expected_rotation
        )

        diagnostics.append((
            info["object"].name,
            pos_error,
            rot_error
        ))

        if (
            pos_error <= POSITION_TOL
            and rot_error <= ROTATION_TOL
        ):

            candidates.append(info)

    # 후보가 정확히 하나일 때만 성공
    if len(candidates) != 1:

        failed.append(instance_id)

        print(
            f"[FAIL] {instance_id} "
            f"{expected_part_id} "
            f"candidates={len(candidates)}"
        )

        for name, pe, re_ in sorted(
            diagnostics,
            key=lambda x: x[1]
        )[:3]:

            print(
                f"    {name} "
                f"pos_error={pe:.8f} "
                f"rot_error={re_:.8f}"
            )

        continue

    info = candidates[0]

    matches.append((
        part,
        info["object"]
    ))

    print(
        f"[MATCH] "
        f"{instance_id:20} "
        f"<-> {info['object'].name}"
    )


# ==========================================
# 8. 매칭 결과 검증
# ==========================================

matched_names = [
    obj.name for _, obj in matches
]

if len(matched_names) != len(set(matched_names)):
    raise RuntimeError(
        "동일 Blender 객체에 중복 매칭 발생"
    )

unmatched_objects = [
    obj.name for obj in mesh_objects
    if obj.name not in matched_names
]

print("\n===== MATCH RESULT =====")

print(f"예상 부품 수: {len(parts)}")
print(f"매칭 성공: {len(matches)}")
print(f"매칭 실패: {len(failed)}")
print(f"미매칭 Blender 객체: {len(unmatched_objects)}")

if failed:
    print("실패 instance_id:", failed)

if unmatched_objects:
    print("미매칭 객체:", unmatched_objects)

if failed or unmatched_objects:

    raise RuntimeError(
        "전체 매칭 실패: BLEND 저장 중단"
    )


# ==========================================
# 9. Custom Properties 저장
# ==========================================

for part, obj in matches:

    instance_id = part["instance_id"]

    is_error = (
        instance_id == error_instance_id
    )

    obj["instance_id"] = instance_id

    obj["part_id"] = part["part_id"]

    obj["color"] = str(
        part["color"]
    )

    obj["target_step"] = target_step

    obj["is_error"] = is_error

    obj["error_type"] = (
        error_type if is_error else "normal"
    )

    obj["ldraw_position"] = part["position"]

    obj["ldraw_matrix"] = [
        value
        for row in part["matrix"]
        for value in row
    ]


# 모델 전체의 메타데이터
scene = bpy.context.scene

scene["product_id"] = (
    label["product_id"] if label else "31146"
)

scene["submodel"] = (
    label["submodel"] if label else "truck"
)

scene["target_step"] = target_step

scene["error_type"] = error_type

scene["error_instance_id"] = (
    error_instance_id or ""
)

if label:
    scene["error_label_json"] = json.dumps(label)
elif "error_label_json" in scene:
    del scene["error_label_json"]


# ==========================================
# 10. BLEND 저장
# ==========================================

if args.output is not None:

    output = args.output.resolve()

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    bpy.ops.wm.save_as_mainfile(
        filepath=str(output)
    )

    print(f"\n저장 완료: {output}")

else:

    print(
        "\n테스트 모드: "
        "기존 BLEND 파일 변경 없음"
    )

print("\n모든 부품 매칭 완료")
