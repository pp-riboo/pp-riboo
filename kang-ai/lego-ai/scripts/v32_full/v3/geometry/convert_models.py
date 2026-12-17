
import bpy
import argparse
import sys
from pathlib import Path

# V3: immutable per-assembly settings, supplied by the geometry runner.
import sys as _v3_sys
_v3_sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime_config import load_runtime
CFG, ROOT = load_runtime()
ASSEMBLY_ID = CFG["assembly_id"]
PRODUCT_ID = CFG["product_id"]

# 1. 실행 인수 설정
parser = argparse.ArgumentParser()

parser.add_argument("--input", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)

parser.add_argument(
    "--ldraw",
    type=Path,
    default=Path(CFG["ldraw"])
)

argv = sys.argv
argv = argv[argv.index("--") + 1:] if "--" in argv else []

args = parser.parse_args(argv)

INPUT = args.input.resolve()
OUTPUT = args.output.resolve()
LDRAW = args.ldraw.resolve()

# 2. 경로 검사
if not INPUT.is_file():
    raise FileNotFoundError(INPUT)

if not (LDRAW / "parts").is_dir():
    raise FileNotFoundError(LDRAW / "parts")

if not (LDRAW / "p").is_dir():
    raise FileNotFoundError(LDRAW / "p")

if not (LDRAW / "LDConfig.ldr").is_file():
    raise FileNotFoundError(LDRAW / "LDConfig.ldr")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

# 3. ImportLDraw 활성화
bpy.ops.preferences.addon_enable(
    module="io_scene_importldraw"
)

# 4. 기존 객체 제거
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)

# 5. MPD 불러오기
print(f"\nMPD 불러오는 중: {INPUT}")
print(f"LDraw 경로: {LDRAW}")

result = bpy.ops.import_scene.importldraw(
    filepath=str(INPUT),
    ldrawPath=str(LDRAW),
    realScale=1.0,
    addEnvironment=False,
    positionCamera=False,
    positionOnGround=False,
    importCameras=False,
    flatten=False,
    instanceStuds=False
)

if "FINISHED" not in result:
    raise RuntimeError("MPD 불러오기 실패")

# 6. 불필요한 객체 제거
for obj in list(bpy.context.scene.objects):
    if (
        obj.type in {"CAMERA", "LIGHT"}
        or obj.name.startswith("LegoGroundPlane")
    ):
        bpy.data.objects.remove(obj, do_unlink=True)

bpy.context.view_layer.update()

# 7. 메시 객체 확인
mesh_objects = [
    obj for obj in bpy.context.scene.objects
    if obj.type == "MESH"
    and len(obj.data.vertices) > 0
]

if not mesh_objects:
    raise RuntimeError("레고 메시 객체가 없습니다.")

print(f"메시 객체 수: {len(mesh_objects)}")

for obj in mesh_objects:
    print(
        f"{obj.name:40} "
        f"vertices={len(obj.data.vertices):6} "
        f"materials={len(obj.data.materials)}"
    )

# 8. 부모 관계 제거
# 실제 3D 배치 좌표는 그대로 유지
world_matrices = [
    (obj, obj.matrix_world.copy())
    for obj in mesh_objects
]

for obj, matrix in world_matrices:
    obj.parent = None
    obj.matrix_world = matrix

# 9. 불필요한 Empty 객체 제거
for obj in list(bpy.context.scene.objects):
    if obj.type == "EMPTY":
        bpy.data.objects.remove(obj, do_unlink=True)

bpy.context.view_layer.update()

# 10. BLEND 파일 저장
bpy.ops.wm.save_as_mainfile(
    filepath=str(OUTPUT)
)

print("\n변환 완료")
print("-" * 50)
print(f"원본: {INPUT}")
print(f"저장: {OUTPUT}")
print(f"메시 객체 수: {len(mesh_objects)}")
