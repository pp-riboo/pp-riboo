
from pathlib import Path
from functools import lru_cache
from collections import Counter
import argparse
import json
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
args = parser.parse_args()

LDRAW = args.ldraw
SHADOW = Path(CFG["shadow"])

INPUT = (
    ROOT / "assets" / "parsed_parts"
    / f"{ASSEMBLY_ID}_step_{args.step:03d}.json"
)

MPD = (
    ROOT / "models" / "normal" / ASSEMBLY_ID
    / f"step_{args.step:03d}.mpd"
)

OUTPUT = ROOT / "assets" / "parsed_snaps"
OUTPUT.mkdir(parents=True, exist_ok=True)

for directory in [LDRAW, SHADOW]:
    if not (directory / "parts").is_dir():
        raise FileNotFoundError(directory)

parts = json.loads(INPUT.read_text(encoding="utf-8"))


# 1. 파일 이름 정규화 및 라이브러리 인덱싱

def normalize(name):
    return name.replace("\\", "/").strip().lower()


def index_library(root):
    return {
        normalize(str(p.relative_to(root))): p
        for p in root.rglob("*.dat")
    }


geometry = index_library(LDRAW)
shadow = index_library(SHADOW)


# 2. MPD에 내장된 DAT 파일 추출

embedded = {}
current = None

for line in MPD.read_text(
    encoding="utf-8-sig"
).splitlines():

    match = re.match(
        r"^0\s+FILE\s+(.+)$", line.strip(), re.I
    )

    if match:
        name = normalize(match.group(1))
        current = name if name.endswith(".dat") else None

        if current:
            embedded[f"embedded/{current}"] = []

    elif line.strip().upper() == "0 NOFILE":
        current = None

    elif current:
        embedded[f"embedded/{current}"].append(line)


# 3. 참조 파일 탐색

def lookup(name, index, parent=""):
    name = normalize(name)
    folder = parent.rpartition("/")[0]

    candidates = [
        f"{folder}/{name}" if folder else name,
        f"embedded/{name}",
        f"parts/{name}",
        f"p/{name}",
        name
    ]

    for candidate in candidates:
        if candidate in index:
            return candidate

    return None


def geometry_lines(key):
    if key in embedded:
        return embedded[key]

    return geometry[key].read_text(
        encoding="utf-8-sig",
        errors="replace"
    ).splitlines()


# 4. Shadow 명령어 분석

def parse_meta(line):
    match = re.match(
        r"^0\s+!LDCAD\s+(SNAP_\w+)(.*)$",
        line.strip(), re.I
    )

    if not match:
        return None

    command = match.group(1).upper()

    params = {
        key.lower(): value.strip()
        for key, value in re.findall(
            r"\[([^=\]]+)=([^\]]*)\]",
            match.group(2)
        )
    }

    return command, params


def vector(value):
    return np.array(value.split(), dtype=float)


def orientation(params):
    return vector(
        params.get("ori", "1 0 0 0 1 0 0 0 1")
    ).reshape(3, 3)


# 5. Grid 반복 배치 해석

def grid_offsets(grid):

    if not grid:
        return [np.zeros(3)]

    tokens = grid.split()
    index = 0

    def read_count():
        nonlocal index

        centered = tokens[index].upper() == "C"

        if centered:
            index += 1

        count = int(tokens[index])
        index += 1

        return count, centered

    nx, cx = read_count()
    nz, cz = read_count()

    if len(tokens[index:]) != 2:
        raise ValueError(f"지원하지 않는 grid: {grid}")

    dx, dz = map(float, tokens[index:])

    if nx < 1 or nz < 1 or nx * nz > 10000:
        raise ValueError(f"잘못된 grid: {grid}")

    return [
        np.array([
            (x - (nx - 1) / 2 if cx else x) * dx,
            0.0,
            (z - (nz - 1) / 2 if cz else z) * dz
        ])
        for x in range(nx)
        for z in range(nz)
    ]


# 6. 좌표 변환 함수

def rigid(matrix):
    return (
        np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6)
        and np.isclose(np.linalg.det(matrix), 1.0, atol=1e-6)
    )


def transform_snap(snap, matrix, position):

    result = snap.copy()

    result["position"] = (
        matrix @ np.array(snap["position"]) + position
    ).tolist()

    result["matrix"] = (
        matrix @ np.array(snap["matrix"])
    ).tolist()

    return result


# 7. SNAP_CYL / SNAP_INCL / SNAP_CLEAR 처리

def apply_meta(
    line, snaps, notes, source, allow_include=True
):

    parsed = parse_meta(line)

    if not parsed:
        return

    command, params = parsed

    try:
        if command == "SNAP_CLEAR":

            snap_id = params.get("id")

            if snap_id:
                snaps[:] = [
                    s for s in snaps
                    if s["id"].lower() != snap_id.lower()
                ]
            else:
                snaps.clear()

            return

        if command not in ("SNAP_CYL", "SNAP_INCL"):
            notes.add(f"unsupported:{command}")
            return

        position = vector(params.get("pos", "0 0 0"))
        matrix = orientation(params)

        if position.shape != (3,) or not rigid(matrix):
            notes.add(f"unsupported_transform:{source}")
            return

        offsets = grid_offsets(params.get("grid"))

        if command == "SNAP_CYL":

            if "secs" not in params:
                notes.add(f"missing_secs:{source}")
                return

            for offset in offsets:

                snaps.append({
                    "type": "CYL",
                    "id": params.get("id", ""),
                    "gender": params.get("gender", "M"),
                    "secs": params["secs"],
                    "group": params.get("group", ""),
                    "caps": params.get("caps", "one"),
                    "center": params.get("center", "false"),
                    "slide": params.get("slide", "false"),
                    "position": (
                        position + matrix @ offset
                    ).tolist(),
                    "matrix": matrix.tolist(),
                    "source": source,
                    "raw_params": params
                })

        elif command == "SNAP_INCL":

            if not allow_include:
                notes.add(f"nested_include:{source}")
                return

            key = lookup(
                params["ref"], shadow, source
            )

            if key is None:
                notes.add(f"missing_include:{params['ref']}")
                return

            scale = vector(params.get("scale", "1 1 1"))

            if not np.allclose(scale, np.ones(3)):
                notes.add(f"scaled_include:{key}")
                return

            included = []

            for item in shadow[key].read_text(
                encoding="utf-8-sig",
                errors="replace"
            ).splitlines():

                apply_meta(
                    item, included, notes,
                    key, allow_include=False
                )

            for offset in offsets:
                origin = position + matrix @ offset

                for snap in included:
                    result = transform_snap(
                        snap, matrix, origin
                    )

                    if params.get("id"):
                        result["id"] = params["id"]

                    snaps.append(result)

    except (ValueError, KeyError, IndexError) as e:
        notes.add(f"parse_error:{source}:{e}")


# 8. LDraw 하위 형상의 결합 정보 상속

geometry_index = {**geometry, **embedded}


@lru_cache(maxsize=None)
def collect_local_snaps(key, ancestors=()):

    if key in ancestors:
        return [], {f"cycle:{key}"}

    snaps = []
    notes = set()

    for line in geometry_lines(key):

        tokens = line.strip().split(maxsplit=14)

        if len(tokens) == 15 and tokens[0] == "1":

            reference = lookup(
                tokens[14], geometry_index, key
            )

            if reference is None:
                notes.add(
                    f"missing_geometry:{tokens[14]}"
                )
                continue

            position = np.array(
                tokens[2:5], dtype=float
            )

            matrix = np.array(
                tokens[5:14], dtype=float
            ).reshape(3, 3)

            child_snaps, child_notes = collect_local_snaps(
                reference, ancestors + (key,)
            )

            notes.update(child_notes)

            if not rigid(matrix):

                if child_snaps:
                    notes.add(
                        f"scaled_or_mirrored:{reference}"
                    )

                continue

            snaps.extend(
                transform_snap(s, matrix, position)
                for s in child_snaps
            )

        else:
            apply_meta(line, snaps, notes, key)

    # LDraw 형상에서 상속받은 정보를 먼저 처리하고
    # 해당 부품의 Shadow 정보를 추가 적용
    shadow_key = key if key in shadow else None

    if key.startswith("embedded/"):
        shadow_key = lookup(
            key[len("embedded/"):], shadow
        )

    if shadow_key:

        for line in shadow[shadow_key].read_text(
            encoding="utf-8-sig",
            errors="replace"
        ).splitlines():

            apply_meta(
                line, snaps, notes, shadow_key
            )

    return snaps, notes


# 9. 부품 좌표계 → 전체 모델 좌표계

results = []
status_counts = Counter()

for part in parts:

    key = lookup(
        part["part_id"], geometry_index
    )

    if key:
        local_snaps, notes = collect_local_snaps(key)
    else:
        local_snaps = []
        notes = {f"missing_part:{part['part_id']}"}

    matrix = np.array(part["matrix"])
    position = np.array(part["position"])

    world_snaps = []

    for i, snap in enumerate(local_snaps, start=1):

        world = transform_snap(
            snap, matrix, position
        )

        world["snap_id"] = (
            f"{part['instance_id']}/snap_{i:03d}"
        )

        world["local_position"] = snap["position"]
        world["local_matrix"] = snap["matrix"]

        world_snaps.append(world)

    if not world_snaps:
        status = "NO_SNAPS"
    elif notes:
        status = "PARTIAL"
    else:
        status = "PARSED"

    status_counts[status] += 1

    results.append({
        **part,
        "snap_count": len(world_snaps),
        "snap_status": status,
        "notes": sorted(notes),
        "snaps": world_snaps
    })

    print(
        f"{part['instance_id']:25} "
        f"{part['part_id']:15} "
        f"snaps={len(world_snaps):3} "
        f"{status}"
    )


# 10. 결과 저장

output_file = (
    OUTPUT / f"{ASSEMBLY_ID}_step_{args.step:03d}_snaps.json"
)

output_file.write_text(
    json.dumps(results, indent=4, ensure_ascii=False),
    encoding="utf-8"
)

total_snaps = sum(
    r["snap_count"] for r in results
)

types_with_snaps = {
    r["part_id"] for r in results
    if r["snap_count"] > 0
}

print("-" * 70)
print(f"전체 부품 수: {len(results)}")
print(f"전체 결합점 수: {total_snaps}")
print(
    f"결합점 확보 부품 종류: "
    f"{len(types_with_snaps)}/"
    f"{len(set(p['part_id'] for p in parts))}"
)

print(f"PARSED: {status_counts['PARSED']}")
print(f"PARTIAL: {status_counts['PARTIAL']}")
print(f"NO_SNAPS: {status_counts['NO_SNAPS']}")
print(f"저장 완료: {output_file}")
