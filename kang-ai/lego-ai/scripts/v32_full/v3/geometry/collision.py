
from pathlib import Path
from itertools import combinations
from mathutils.bvhtree import BVHTree
import argparse
import json
import sys
import re
import numpy as np

# V3: immutable per-assembly settings, supplied by the geometry runner.
import sys as _v3_sys
_v3_sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime_config import load_runtime
CFG, ROOT = load_runtime()
ASSEMBLY_ID = CFG["assembly_id"]
PRODUCT_ID = CFG["product_id"]

parser = argparse.ArgumentParser()
parser.add_argument("--step", type=int, default=29)
parser.add_argument(
    "--ldraw",
    type=Path,
    default=Path(CFG["ldraw"])
)
parser.add_argument("--probe", default=None)
parser.add_argument(
    "--delta",
    nargs=3,
    type=float,
    default=[0, 0, 0]
)

# Blender 실행 인수 분리
argv = sys.argv
argv = argv[argv.index("--") + 1:] if "--" in argv else []

args = parser.parse_args(argv)

LDRAW = args.ldraw

PARTS_FILE = (
    ROOT / "assets" / "parsed_parts"
    / f"{ASSEMBLY_ID}_step_{args.step:03d}.json"
)

CONNECTION_FILE = (
    ROOT / "assets" / "connectivity"
    / f"{ASSEMBLY_ID}_step_{args.step:03d}_connections.json"
)

MPD = (
    ROOT / "models" / "normal" / ASSEMBLY_ID
    / f"step_{args.step:03d}.mpd"
)

OUTPUT = ROOT / "assets" / "collision"
OUTPUT.mkdir(parents=True, exist_ok=True)

if not (LDRAW / "parts").is_dir():
    raise FileNotFoundError(LDRAW)

parts = json.loads(
    PARTS_FILE.read_text(encoding="utf-8")
)

connections = json.loads(
    CONNECTION_FILE.read_text(encoding="utf-8")
)


# 1. LDraw 라이브러리 인덱싱

def normalize(name):
    return name.replace("\\", "/").strip().lower()


library = {
    normalize(str(p.relative_to(LDRAW))): p
    for p in LDRAW.rglob("*")
    if p.is_file() and p.suffix.lower() == ".dat"
}


# 2. MPD 내부 DAT 파일 추출

embedded = {}
current = None

for line in MPD.read_text(
    encoding="utf-8-sig"
).splitlines():

    match = re.match(
        r"^0\s+FILE\s+(.+)$",
        line.strip(),
        re.I
    )

    if match:
        name = normalize(match.group(1))

        current = (
            f"embedded/{name}"
            if name.endswith(".dat")
            else None
        )

        if current:
            embedded[current] = []

    elif line.strip().upper() == "0 NOFILE":
        current = None

    elif current is not None:
        embedded[current].append(line)


def resolve(name, parent=""):

    name = normalize(name)
    folder = parent.rpartition("/")[0]

    candidates = [
        f"embedded/{name}",
        f"{folder}/{name}" if folder else name,
        f"parts/{name}",
        f"p/{name}",
        name
    ]

    for key in candidates:

        if key in embedded or key in library:
            return key

    raise FileNotFoundError(
        f"형상 파일 누락: {name}, parent={parent}"
    )


def read_lines(key):

    if key in embedded:
        return embedded[key]

    return library[key].read_text(
        encoding="utf-8-sig",
        errors="replace"
    ).splitlines()


# 3. DAT 파일을 삼각형 데이터로 변환

mesh_cache = {}


def load_triangles(key, ancestors=()):

    if key in ancestors:
        raise ValueError(f"순환 참조: {key}")

    if key in mesh_cache:
        return mesh_cache[key]

    chunks = []

    for line in read_lines(key):

        tokens = line.strip().split(maxsplit=14)

        if not tokens:
            continue

        line_type = tokens[0]

        # Type 1: 하위 형상 참조
        if line_type == "1" and len(tokens) == 15:

            position = np.array(
                tokens[2:5], dtype=float
            )

            matrix = np.array(
                tokens[5:14], dtype=float
            ).reshape(3, 3)

            child_key = resolve(tokens[14], key)

            child = load_triangles(
                child_key,
                ancestors + (key,)
            )

            transformed = (
                child @ matrix.T + position
            )

            chunks.append(transformed)

        # Type 3: 삼각형
        elif line_type == "3":

            values = np.array(
                line.split()[2:11],
                dtype=float
            )

            chunks.append(
                values.reshape(1, 3, 3)
            )

        # Type 4: 사각형 → 삼각형 2개
        elif line_type == "4":

            values = np.array(
                line.split()[2:14],
                dtype=float
            ).reshape(4, 3)

            triangles = np.array([
                values[[0, 1, 2]],
                values[[0, 2, 3]]
            ])

            chunks.append(triangles)

    if chunks:

        result = np.concatenate(chunks, axis=0)

        # 면적이 0인 삼각형 제거
        normal = np.cross(
            result[:, 1] - result[:, 0],
            result[:, 2] - result[:, 0]
        )

        valid = (
            np.linalg.norm(normal, axis=1) > 1e-8
        )

        result = result[valid]

    else:
        result = np.empty((0, 3, 3))

    mesh_cache[key] = result

    return result


# 4. 개별 부품의 BVH 생성

def build_instance(part, delta=None):

    key = resolve(part["part_id"])

    local_triangles = load_triangles(key)

    if len(local_triangles) == 0:
        raise ValueError(
            f"비어 있는 부품 형상: {part['part_id']}"
        )

    position = np.array(
        part["position"], dtype=float
    )

    matrix = np.array(
        part["matrix"], dtype=float
    )

    if delta is not None:
        position += np.array(delta, dtype=float)

    world_triangles = (
        local_triangles @ matrix.T + position
    )

    vertices = world_triangles.reshape(-1, 3)

    faces = np.arange(
        len(vertices)
    ).reshape(-1, 3)

    tree = BVHTree.FromPolygons(
        vertices.tolist(),
        faces.tolist(),
        all_triangles=True,
        epsilon=0.0
    )

    return {
        "instance_id": part["instance_id"],
        "part_id": part["part_id"],
        "triangle_count": len(world_triangles),
        "min": vertices.min(axis=0),
        "max": vertices.max(axis=0),
        "tree": tree
    }


instances = {}
part_index = {}

print("\n3D 부품 형상 생성")

for part in parts:

    instance_id = part["instance_id"]

    instance = build_instance(part)

    instances[instance_id] = instance
    part_index[instance_id] = part

    print(
        f"{instance_id:25} "
        f"{part['part_id']:15} "
        f"triangles={instance['triangle_count']}"
    )


# 5. AABB 검사

def aabb_overlap(a, b):

    return bool(
        np.all(a["max"] >= b["min"])
        and np.all(b["max"] >= a["min"])
    )


# 6. BVH 표면 교차 검사

def surface_hits(a, b):

    if not aabb_overlap(a, b):
        return set()

    return set(
        a["tree"].overlap(b["tree"])
    )


# 7. 정상 모델 기준 데이터 생성

known_edges = {
    tuple(sorted([
        item["part_a"],
        item["part_b"]
    ]))
    for item in connections["connections"]
}

baseline = {}
baseline_records = []

aabb_count = 0

for a_id, b_id in combinations(
    sorted(instances), 2
):

    a = instances[a_id]
    b = instances[b_id]

    if not aabb_overlap(a, b):
        continue

    aabb_count += 1

    hits = surface_hits(a, b)

    if not hits:
        continue

    key = (a_id, b_id)

    baseline[key] = hits

    baseline_records.append({
        "part_a": a_id,
        "part_b": b_id,
        "part_a_type": a["part_id"],
        "part_b_type": b["part_id"],
        "surface_hits": len(hits),
        "snap_connected": key in known_edges
    })


summary = {
    "total_parts": len(instances),
    "unique_part_meshes": len({
        p["part_id"] for p in parts
    }),
    "total_triangles": sum(
        p["triangle_count"]
        for p in instances.values()
    ),
    "total_part_pairs": (
        len(instances) * (len(instances) - 1) // 2
    ),
    "aabb_candidate_pairs": aabb_count,
    "baseline_surface_overlap_pairs": len(baseline),
    "baseline_snap_connected_pairs": sum(
        item["snap_connected"]
        for item in baseline_records
    )
}

result = {
    "step": args.step,
    "summary": summary,
    "baseline": baseline_records
}


# 8. 고의 이동 테스트

if args.probe:

    if args.probe not in part_index:
        raise ValueError(
            f"부품 ID 없음: {args.probe}"
        )

    moved = build_instance(
        part_index[args.probe],
        delta=args.delta
    )

    probe_records = []

    for other_id in sorted(instances):

        if other_id == args.probe:
            continue

        key = tuple(sorted([
            args.probe,
            other_id
        ]))

        if key[0] == args.probe:
            a, b = moved, instances[other_id]
        else:
            a, b = instances[other_id], moved

        before = baseline.get(key, set())
        after = surface_hits(a, b)

        new_hits = after - before

        if not before and not after:
            continue

        probe_records.append({
            "other_instance": other_id,
            "other_part": instances[other_id]["part_id"],
            "before_hits": len(before),
            "after_hits": len(after),
            "new_triangle_pairs": len(new_hits),
            "new_overlap_pair": bool(after and not before)
        })

    result["probe"] = {
        "instance_id": args.probe,
        "delta": args.delta,
        "new_overlap_pairs": sum(
            p["new_overlap_pair"]
            for p in probe_records
        ),
        "changed_surface_pairs": sum(
            p["new_triangle_pairs"] > 0
            for p in probe_records
        ),
        "details": probe_records
    }


# 9. 검사 결과 저장

output_file = (
    OUTPUT
    / f"{ASSEMBLY_ID}_step_{args.step:03d}_collision.json"
)

output_file.write_text(
    json.dumps(result, indent=4),
    encoding="utf-8"
)

print("\n정상 모델 충돌 검사 완료")
print("-" * 60)

for key, value in summary.items():
    print(f"{key:35}: {value}")

if "probe" in result:

    print("\n고의 이동 테스트")
    print("-" * 60)

    print(f"이동 부품: {args.probe}")
    print(f"이동 거리: {args.delta}")

    print(
        "새로운 교차 부품 쌍:",
        result["probe"]["new_overlap_pairs"]
    )

    print(
        "새로운 표면 교차가 발생한 부품 쌍:",
        result["probe"]["changed_surface_pairs"]
    )

print("-" * 60)
print(f"저장 완료: {output_file}")
