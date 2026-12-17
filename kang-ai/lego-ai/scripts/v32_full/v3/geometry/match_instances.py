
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

parser.add_argument("--product-id", required=True)
parser.add_argument("--assembly-id", required=True)
parser.add_argument("--source-mpd", type=Path, required=True)
parser.add_argument("--ldraw", type=Path, required=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compound_parts import children, embedded_dat, resolve_groups, bounded_transform_compatible, POSITION_FALLBACK_M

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
    r"step_(\d+)$",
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

    if label["product_id"] != args.product_id or label["submodel"] != args.assembly_id:
        raise RuntimeError("Label namespace mismatch")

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

# First reserve one-to-one matches; only expand unmatched pure assembly DATs.
embedded = embedded_dat(args.source_mpd)

def candidates(part):
    pos = convert_position(part["position"])
    rot = convert_rotation(part["matrix"])
    return [i for i, info in enumerate(objects)
            if info["part_id"] == normalize(part["part_id"])
            and info["color"] == str(part["color"])
            and (info["position"] - pos).length <= POSITION_TOL
            and rotation_error(info["rotation"], rot) <= ROTATION_TOL]

def rounded_candidates(part):
    pos = convert_position(part["position"])
    rot = convert_rotation(part["matrix"])
    ident = part.get("instance_id", "component")
    same_type = [(i, info) for i, info in enumerate(objects)
                 if info["part_id"] == normalize(part["part_id"])]
    same_color = [(i, info) for i, info in same_type if info["color"] == str(part["color"])]
    nearby = [(i, info) for i, info in same_color if (info["position"] - pos).length <= POSITION_FALLBACK_M]
    # Keep the strict pass unchanged; require a unique same-type/color candidate within the bounded fallback radius.
    if len(nearby) == 1:
        i, info = nearby[0]
        if bounded_transform_compatible(rot, info["rotation"], (info["position"]-pos).length,
                                        strict_position=POSITION_TOL, strict_rotation=ROTATION_TOL):
            print(f"[BOUNDED TRANSFORM CANDIDATE] {ident} {part['part_id']} -> {info['object'].name} "
                  f"position_error_m={(info['position']-pos).length:.9g} matrix_error={rotation_error(info['rotation'],rot):.9g}", flush=True)
            return [i]
    closest = sorted(same_type, key=lambda item: (item[1]["position"]-pos).length)[:3]
    print(f"[MATCH DIAGNOSTIC] {ident} {part['part_id']} color={part['color']} nearby={len(nearby)} "
          f"same_type={len(same_type)} same_color={len(same_color)}", flush=True)
    for i, info in closest:
        print(f"  candidate={info['object'].name} color={info['color']} "
              f"position_error_m={(info['position']-pos).length:.9g} "
              f"matrix_error={rotation_error(info['rotation'],rot):.9g}", flush=True)
    return []

try:
    groups = resolve_groups(parts, objects, candidates,
                            lambda part: children(part, args.ldraw, embedded), fallback=rounded_candidates)
except ValueError as exc:
    from collections import Counter
    print("Expected part types:", Counter(normalize(p["part_id"]) for p in parts))
    print("Actual mesh types:", Counter(p["part_id"] for p in objects))
    raise RuntimeError(str(exc)) from exc

for part in parts:
    instance_id = part["instance_id"]
    group = groups[instance_id]
    is_error = instance_id == error_instance_id
    if len(group)>1:
        print(f"[COMPOUND MATCH] {instance_id} {part['part_id']} -> {[info['object'].name for _,info in group]}")
    for index, (component, info) in enumerate(group):
        obj = info["object"]
        obj["instance_id"] = instance_id
        obj["part_id"] = part["part_id"]
        obj["color"] = str(part["color"])
        obj["target_step"] = target_step
        obj["is_error"] = is_error
        obj["error_type"] = error_type if is_error else "normal"
        # Logical part transform, not component transform.
        obj["ldraw_position"] = part["position"]
        obj["ldraw_matrix"] = [v for row in part["matrix"] for v in row]
        obj["component_index"] = index
        obj["component_count"] = len(group)
        obj["component_part_id"] = component["part_id"]
        obj["component_color"] = str(component["color"])
        obj["component_ldraw_position"] = component["position"]
        obj["component_ldraw_matrix"] = [v for row in component["matrix"] for v in row]

print(f"[MATCH PASS] logical={len(groups)}, meshes={len(mesh_objects)}, compound={sum(len(g)>1 for g in groups.values())}")

# 모델 전체의 메타데이터
scene = bpy.context.scene

scene["product_id"] = (
    args.product_id
)

scene["submodel"] = (
    args.assembly_id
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
