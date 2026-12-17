
import blenderproc as bproc

import bpy
import argparse
import json
import numpy as np

from pathlib import Path
from mathutils import Vector
from PIL import Image


# ==========================================
# 1. 경로 및 실행 인수 설정
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

BLEND_DIR = ROOT / "models" / "blend_42"

PARTS_DIR = ROOT / "assets" / "parsed_parts"

ERROR_DIR = ROOT / "models" / "errors_v4" / "truck"

parser = argparse.ArgumentParser()

parser.add_argument("--step", type=int, required=True)
parser.add_argument("--error", type=str, required=True)

parser.add_argument(
    "--variant",
    choices=["normal", "error"],
    required=True
)

parser.add_argument("--views", type=int, default=3)
parser.add_argument("--resolution", type=int, default=512)
parser.add_argument("--samples", type=int, default=32)
parser.add_argument("--seed", type=int, default=42)

args = parser.parse_args()

if min(args.views, args.resolution, args.samples) < 1:
    raise ValueError("views, resolution, samples는 양수여야 합니다.")

STEP = f"step_{args.step:03d}"

NORMAL_BLEND = (
    BLEND_DIR / "normal" / "truck"
    / f"{STEP}.blend"
)

ERROR_BLEND = (
    BLEND_DIR / "errors" / "truck"
    / STEP / f"{args.error}.blend"
)

PARTS_JSON = (
    PARTS_DIR / f"truck_{STEP}.json"
)

LABEL_JSON = (
    ERROR_DIR / STEP / args.error / "label.json"
)

OUTPUT = (
    ROOT / "dataset" / "train_v2"
    / STEP / args.error / args.variant
)

for path in [
    NORMAL_BLEND,
    ERROR_BLEND,
    PARTS_JSON,
    LABEL_JSON
]:
    if not path.is_file():
        raise FileNotFoundError(path)

OUTPUT.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(args.seed)


# ==========================================
# 2. 정상 부품 정보 및 오류 라벨
# ==========================================

parts = json.loads(
    PARTS_JSON.read_text(encoding="utf-8")
)

label = json.loads(
    LABEL_JSON.read_text(encoding="utf-8")
)

error_instance_id = label["instance_id"]
error_type = label["error_type"]

if int(label["target_step"]) != args.step:
    raise RuntimeError("단계 정보 불일치")

# 정상 모델 기준으로 정수 ID 부여
instance_to_index = {
    part["instance_id"]: i + 1
    for i, part in enumerate(parts)
}

index_to_instance = {
    v: k for k, v in instance_to_index.items()
}

if len(instance_to_index) != len(parts):
    raise RuntimeError("중복 instance_id 발견")

if error_instance_id not in instance_to_index:
    raise RuntimeError("오류 부품 ID 확인 실패")

error_index = instance_to_index[error_instance_id]


# ==========================================
# 3. BlenderProc 초기화
# ==========================================

bproc.init()

print("\n===== RENDER DATASET =====")
print("Blender version:", bpy.app.version_string)
print("Step:", args.step)
print("Variant:", args.variant)
print("Error type:", error_type)
print("Error instance:", error_instance_id)
print("Error index:", error_index)


# ==========================================
# 4. 정상 및 오류 BLEND 불러오기
# ==========================================

def load_model(path):

    loaded = bproc.loader.load_blend(
        str(path),
        obj_types=["mesh"]
    )

    objects = [
        obj.blender_obj
        for obj in loaded
    ]

    if not objects:
        raise RuntimeError(f"메시 로드 실패: {path}")

    for obj in objects:

        if "instance_id" not in obj:
            raise RuntimeError(
                f"instance_id 없음: {obj.name}"
            )

    return objects


normal_objects = load_model(NORMAL_BLEND)
error_objects = load_model(ERROR_BLEND)

bpy.context.view_layer.update()

normal_ids = [
    str(obj["instance_id"])
    for obj in normal_objects
]

error_ids = [
    str(obj["instance_id"])
    for obj in error_objects
]

expected_normal = set(instance_to_index)

expected_error = expected_normal.copy()

if error_type == "missing":
    expected_error.remove(error_instance_id)

if (
    set(normal_ids) != expected_normal
    or len(normal_ids) != len(expected_normal)
):
    raise RuntimeError("정상 모델 부품 ID 불일치")

if (
    set(error_ids) != expected_error
    or len(error_ids) != len(expected_error)
):
    raise RuntimeError("오류 모델 부품 ID 불일치")


# ==========================================
# 5. 공통 촬영 영역 계산
# ==========================================

# 정상과 오류 모델의 전체 영역을 함께 계산하여
# 두 이미지에서 동일한 카메라 위치를 사용한다.

corners = []

for obj in normal_objects + error_objects:

    for corner in obj.bound_box:

        world = obj.matrix_world @ Vector(corner)

        corners.append(list(world))

corners = np.asarray(corners)

bbox_min = corners.min(axis=0)
bbox_max = corners.max(axis=0)

center = (bbox_min + bbox_max) / 2

radius = max(
    float(np.linalg.norm(bbox_max - bbox_min) / 2),
    0.005
)

print("Model center:", center)
print("Model radius:", radius)


# ==========================================
# 6. 렌더링할 모델만 남기기
# ==========================================

if args.variant == "normal":

    lego_objects = normal_objects
    remove_objects = error_objects

else:

    lego_objects = error_objects
    remove_objects = normal_objects

for obj in remove_objects:
    bpy.data.objects.remove(obj, do_unlink=True)

bpy.context.view_layer.update()

print("LEGO mesh count:", len(lego_objects))


# ==========================================
# 7. 정수 ID 및 부품 메타데이터 설정
# ==========================================

object_metadata = {}

for obj in lego_objects:

    instance_id = str(obj["instance_id"])

    index = instance_to_index[instance_id]

    # BlenderProc의 자동 Segmentation에 사용
    obj["lego_index"] = index

    object_metadata[index] = {
        "instance_id": instance_id,
        "part_id": str(obj["part_id"]),
        "color": str(obj["color"]),
        "is_error": bool(obj["is_error"]),
        "world_matrix": [
            list(row)
            for row in obj.matrix_world
        ],
        "ldraw_position": list(
            obj["ldraw_position"]
        ),
        "ldraw_matrix": list(
            obj["ldraw_matrix"]
        )
    }


# ==========================================
# 8. 촬영 배경 생성
# ==========================================

background_color = rng.uniform(
    0.08, 0.45, size=3
)

floor_z = float(
    bbox_min[2] - 0.0001
)

bpy.ops.mesh.primitive_plane_add(
    size=radius * 40,
    location=(
        float(center[0]),
        float(center[1]),
        floor_z
    )
)

floor = bpy.context.object

floor.name = "DatasetBackground"

# 0은 배경
floor["lego_index"] = 0

floor_material = bpy.data.materials.new(
    name="DatasetBackgroundMaterial"
)

floor_material.use_nodes = True

bsdf = floor_material.node_tree.nodes.get(
    "Principled BSDF"
)

bsdf.inputs["Base Color"].default_value = (
    *background_color.tolist(),
    1.0
)

bsdf.inputs["Roughness"].default_value = 0.85

floor.data.materials.append(floor_material)

bproc.renderer.set_world_background(
    [0.5, 0.5, 0.5],
    strength=0.12
)


# ==========================================
# 9. 조명 생성
# ==========================================

lights_metadata = []

for i in range(3):

    azimuth = rng.uniform(0, 2 * np.pi)

    elevation = rng.uniform(
        np.deg2rad(35),
        np.deg2rad(80)
    )

    direction = np.array([
        np.cos(elevation) * np.cos(azimuth),
        np.cos(elevation) * np.sin(azimuth),
        np.sin(elevation)
    ])

    location = (
        center + direction * radius * 3.0
    )

    light_data = bpy.data.lights.new(
        name=f"AreaLight_{i}",
        type="AREA"
    )

    light_object = bpy.data.objects.new(
        f"AreaLight_{i}",
        light_data
    )

    bpy.context.collection.objects.link(
        light_object
    )

    light_object.location = location.tolist()

    direction_to_model = (
        Vector(center.tolist())
        - light_object.location
    )

    light_object.rotation_euler = (
        direction_to_model
        .to_track_quat("-Z", "Y")
        .to_euler()
    )

    energy = float(
        rng.uniform(60, 150) * radius ** 2
    )

    light_color = rng.uniform(
        0.85, 1.0, size=3
    )

    light_data.energy = energy
    light_data.color = light_color.tolist()
    light_data.shape = "DISK"
    light_data.size = radius * 1.5

    lights_metadata.append({
        "location": location.tolist(),
        "rotation_euler": list(
            light_object.rotation_euler
        ),
        "energy": energy,
        "color": light_color.tolist(),
        "size": light_data.size
    })


# ==========================================
# 10. 카메라 Intrinsic 설정
# ==========================================

width = args.resolution
height = args.resolution

focal = width * 1.1

K = np.array([
    [focal, 0, (width - 1) / 2],
    [0, focal, (height - 1) / 2],
    [0, 0, 1]
], dtype=float)

bproc.camera.set_intrinsics_from_K_matrix(
    K,
    width,
    height,
    clip_start=0.0001,
    clip_end=100
)

camera_metadata = []


# ==========================================
# 11. 카메라 위치 무작위 생성
# ==========================================

for view in range(args.views):

    azimuth = rng.uniform(0, 360)
    elevation = rng.uniform(25, 75)

    az = np.deg2rad(azimuth)
    el = np.deg2rad(elevation)

    distance = (
        radius * rng.uniform(2.7, 3.2)
    )

    direction = np.array([
        np.cos(el) * np.cos(az),
        np.cos(el) * np.sin(az),
        np.sin(el)
    ])

    location = (
        center + direction * distance
    )

    # 카메라가 바라보는 지점을 조금씩 변경
    target = (
        center
        + rng.uniform(-0.08, 0.08, size=3)
        * radius
    )

    forward = target - location

    rotation = (
        bproc.camera.rotation_from_forward_vec(
            forward
        )
    )

    cam2world = (
        bproc.math.build_transformation_mat(
            location,
            rotation
        )
    )

    bproc.camera.add_camera_pose(cam2world)

    world2cam = np.linalg.inv(cam2world)

    # Blender 카메라 좌표계 → OpenCV 카메라 좌표계
    blender_to_opencv = np.diag([
        1, -1, -1, 1
    ])

    world2cam_opencv = (
        blender_to_opencv @ world2cam
    )

    camera_metadata.append({
        "view": view,
        "azimuth": float(azimuth),
        "elevation": float(elevation),
        "distance": float(distance),
        "location": location.tolist(),
        "target": target.tolist(),
        "intrinsic_matrix": K.tolist(),
        "camera_to_world_blender": (
            cam2world.tolist()
        ),
        "world_to_camera_blender": (
            world2cam.tolist()
        ),
        "world_to_camera_opencv": (
            world2cam_opencv.tolist()
        )
    })


# ==========================================
# 12. 렌더링 설정
# ==========================================

scene = bpy.context.scene

scene.view_settings.view_transform = "AgX"
scene.view_settings.exposure = 0.0
scene.view_settings.gamma = 1.0

bproc.renderer.set_max_amount_of_samples(
    args.samples
)

bproc.renderer.set_output_format(
    file_format="PNG",
    color_depth=8
)

bpy.context.scene.cycles.seed = args.seed

bproc.renderer.enable_segmentation_output(
    map_by=["lego_index"],
    default_values={
        "lego_index": 0
    }
)

print("\n===== RENDER START =====")

data = bproc.renderer.render()

print("Output keys:", list(data.keys()))

if "lego_index_segmaps" not in data:
    raise RuntimeError(
        "부품 Segmentation Map 생성 실패"
    )

rgb_images = data["colors"]
instance_maps = data["lego_index_segmaps"]

if (
    len(rgb_images) != args.views
    or len(instance_maps) != args.views
):
    raise RuntimeError("렌더링 결과 수 불일치")


# ==========================================
# 13. Bounding Box 계산
# ==========================================

def get_bbox(mask):

    ys, xs = np.where(mask)

    if len(xs) == 0:
        return None

    x_min = int(xs.min())
    y_min = int(ys.min())

    box_width = int(
        xs.max() - xs.min() + 1
    )

    box_height = int(
        ys.max() - ys.min() + 1
    )

    return [
        x_min,
        y_min,
        box_width,
        box_height
    ]


# ==========================================
# 14. 시각화용 색상 테이블
# ==========================================

color_rng = np.random.default_rng(31146)

palette = color_rng.integers(
    40,
    256,
    size=(len(parts) + 1, 3),
    dtype=np.uint8
)

palette[0] = [0, 0, 0]


# ==========================================
# 15. 이미지 및 정답 저장
# ==========================================

for view in range(args.views):

    view_dir = (
        OUTPUT / f"view_{view:04d}"
    )

    view_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    rgb = np.asarray(
        rgb_images[view]
    )

    raw_seg = np.asarray(
        instance_maps[view]
    )

    if raw_seg.shape != (height, width):
        raise RuntimeError("마스크 크기 불일치")

    if not np.all(np.isfinite(raw_seg)):
        raise RuntimeError("잘못된 마스크 값 발견")

    if not np.all(raw_seg == np.rint(raw_seg)):
        raise RuntimeError("정수가 아닌 마스크 값 발견")

    valid_indices = set(object_metadata) | {0}

    if not set(np.unique(raw_seg)).issubset(valid_indices):
        raise RuntimeError("존재하지 않는 부품 ID 발견")

    instance_map = raw_seg.astype(
        np.uint16
    )

    object_mask = (
        instance_map > 0
    ).astype(np.uint8) * 255

    if not np.any(object_mask):
        raise RuntimeError("레고 객체가 렌더링되지 않음")

    target_mask = (
        instance_map == error_index
    ).astype(np.uint8) * 255

    colored_mask = palette[
        instance_map
    ]

    # RGB 이미지
    Image.fromarray(
        rgb[:, :, :3].astype(np.uint8)
    ).save(
        view_dir / "rgb.png"
    )

    # 실제 학습용 정수 마스크
    Image.fromarray(instance_map).save(
        view_dir / "instance_mask.png"
    )

    # 확인용 컬러 마스크
    Image.fromarray(colored_mask).save(
        view_dir / "instance_visual.png"
    )

    # 전체 레고 영역
    Image.fromarray(object_mask).save(
        view_dir / "object_mask.png"
    )

    # 정상 또는 오류 상태의 대상 부품 영역
    Image.fromarray(target_mask).save(
        view_dir / "target_mask.png"
    )

    annotations = []

    for index, metadata in object_metadata.items():

        mask = instance_map == index

        annotations.append({
            "mask_id": index,
            **metadata,
            "visible_pixels": int(mask.sum()),
            "visible": bool(mask.any()),
            "bbox_xywh": get_bbox(mask)
        })

    target_pixels = int(
        (target_mask > 0).sum()
    )

    frame_label = {
        "product_id": "31146",
        "submodel": "truck",
        "target_step": args.step,
        "state_id": (
            STEP if args.variant == "normal"
            else f"{STEP}/{args.error}"
        ),
        "pair_id": (
            f"{STEP}/{args.error}/"
            f"seed_{args.seed}/view_{view:04d}"
        ),
        "variant": args.variant,
        "error_type": (
            "normal"
            if args.variant == "normal"
            else error_type
        ),
        "reference_error": error_type,
        "target_instance_id": error_instance_id,
        "target_mask_id": error_index,
        "target_visible_pixels": target_pixels,
        "target_bbox_xywh": get_bbox(
            target_mask > 0
        ),
        "object_bbox_xywh": get_bbox(
            object_mask > 0
        ),
        "resolution": [width, height],
        "camera": camera_metadata[view],
        "environment": {
            "background_color": (
                background_color.tolist()
            ),
            "floor_z": floor_z,
            "lights": lights_metadata,
            "seed": args.seed,
            "render_samples": args.samples
        },
        "instance_id_mapping": index_to_instance,
        "parts": annotations,
        "source_error_label": label
    }

    (view_dir / "annotation.json").write_text(
        json.dumps(
            frame_label,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(
        f"[SAVED] view={view:04d} "
        f"target_pixels={target_pixels} "
        f"objects={len(annotations)}"
    )


print("\n===== RENDER COMPLETE =====")
print("Variant:", args.variant)
print("Images:", args.views)
print("Output:", OUTPUT)
