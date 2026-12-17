
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
from mathutils import Vector
import argparse
import json
import runpy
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
parser.add_argument("--step", type=int, default=10)
parser.add_argument("--limit", type=int, default=5)
parser.add_argument("--max-move", type=float, default=60)
parser.add_argument(
    "--ldraw", type=Path,
    default=Path(CFG["ldraw"])
)

argv = sys.argv
argv = argv[argv.index("--") + 1:] if "--" in argv else []
args = parser.parse_args(argv)

STEP = args.step
BUDGET = CFG["error_budgets"][str(STEP)]
GEOMETRY_SEED = CFG["geometry_seeds"][str(STEP)]
TOL = 0.05

OUTPUT = (
    ROOT / "models" / "errors_v4" / ASSEMBLY_ID
    / f"step_{STEP:03d}"
)

OUTPUT.mkdir(parents=True, exist_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_parts(step):
    return read_json(
        ROOT / "assets" / "parsed_parts"
        / f"{ASSEMBLY_ID}_step_{step:03d}.json"
    )


# ==========================================
# 1. 기존 분석 데이터 불러오기
# ==========================================

parts = read_json(
    ROOT / "assets" / "parsed_snaps"
    / f"{ASSEMBLY_ID}_step_{STEP:03d}_snaps.json"
)

connections = read_json(
    ROOT / "assets" / "connectivity"
    / f"{ASSEMBLY_ID}_step_{STEP:03d}_connections.json"
)

previous = read_parts(STEP - 1) if STEP > 1 else []

previous_ids = {p["instance_id"] for p in previous}

part_index = {
    p["instance_id"]: p for p in parts
}

new_parts = [
    p for p in parts
    if p["instance_id"] not in previous_ids
]

graph = connections["graph"]

print(f"\nSTEP {STEP}")
print(f"전체 부품: {len(parts)}")
print(f"새로 추가된 부품: {len(new_parts)}")


# ==========================================
# 2. 기존 collision.py 기능 재사용
# ==========================================

old_argv = sys.argv[:]

try:
    sys.argv = [
        old_argv[0], "--",
        "--step", str(STEP),
        "--ldraw", str(args.ldraw)
    ]

    collision = runpy.run_path(
        str(Path(__file__).resolve().parent / "collision.py")
    )
finally:
    sys.argv = old_argv

instances = collision["instances"]
build_instance = collision["build_instance"]
surface_hits = collision["surface_hits"]
load_triangles = collision["load_triangles"]
resolve = collision["resolve"]
baseline = collision["baseline"]


# ==========================================
# 3. 일반 돌기 결합점 필터링
# ==========================================

def axis(snap):
    return -np.array(snap["matrix"])[:, 1]


def supported(s):

    if s["type"] != "CYL":
        return False

    if (
        s["group"] != ""
        or s["caps"] != "one"
        or s["center"] != "false"
        or s["slide"] != "false"
    ):
        return False

    secs = s["secs"].split()

    if s["gender"] == "M":
        return secs == ["R", "6", "4"]

    if s["gender"] == "F":
        return secs in [
            ["R", "6", "4"],
            ["S", "6", "4"]
        ]

    return False


snaps_by_part = {}

for part in parts:

    unique = []
    seen = set()

    for s in part["snaps"]:

        if not supported(s):
            continue

        key = (
            s["gender"],
            s["secs"],
            tuple(np.round(s["position"], 6)),
            tuple(np.round(axis(s), 6))
        )

        if key in seen:
            continue

        seen.add(key)

        unique.append({
            **s,
            "instance_id": part["instance_id"]
        })

    snaps_by_part[part["instance_id"]] = unique


def compatible(a, b):

    return (
        a["gender"] != b["gender"]
        and np.dot(axis(a), axis(b)) >= 0.999
    )


free_ids = {
    s["snap_id"]
    for s in connections["unmatched_snaps"]
}

mates = defaultdict(set)

for connection in connections["connections"]:

    for m in connection["matches"]:

        mates[m["male_snap"]].add(
            m["female_instance"]
        )

        mates[m["female_snap"]].add(
            m["male_instance"]
        )


# ==========================================
# 4. 기존 조립 구조 유지 여부 확인
# ==========================================

def safe_to_remove(pid):

    neighbors = set(graph[pid])

    if not neighbors:
        return False

    # 해당 부품을 제거하고도
    # 기존 이웃들이 연결되어 있는지 검사
    start = next(iter(neighbors))

    visited = {pid, start}
    stack = [start]

    while stack:

        current = stack.pop()

        for other in graph[current]:

            if other not in visited:
                visited.add(other)
                stack.append(other)

    if not neighbors.issubset(visited):
        return False

    # 결합 관계를 해석하지 못한 주변 부품의
    # 지지 구조까지 제거할 위험이 있으면 제외
    for a, b in baseline:

        if pid not in (a, b):
            continue

        other = b if a == pid else a

        if (
            other not in neighbors
            and not set(graph[other]) - {pid}
        ):
            return False

    return True


# ==========================================
# 5. 정상 결합 형상의 상대 배치 기록
# ==========================================

def relative_pose(a, b):

    ra = np.array(a["matrix"])
    rb = np.array(b["matrix"])

    pa = np.array(a["position"])
    pb = np.array(b["position"])

    inv = np.linalg.inv(ra)

    return (
        a["part_id"],
        b["part_id"],
        tuple(np.round(inv @ (pb - pa), 4)),
        tuple(np.round((inv @ rb).flatten(), 4))
    )


normal_templates = set()

# Runner verifies all earlier parts are unchanged prefixes of the final state.
# The union of pair poses across cumulative states equals that of the final state.
for reference_step in [CFG["total_steps"]]:

    reference_parts = read_parts(reference_step)

    for pa, pb in combinations(reference_parts, 2):

        normal_templates.add(relative_pose(pa, pb))
        normal_templates.add(relative_pose(pb, pa))

    print(
        f"STEP {reference_step:03d} 기준 데이터 추가 "
        f"/ 누적 배치 유형: {len(normal_templates)}"
    )

print(
    f"\n전체 정상 배치 유형: {len(normal_templates)}"
)

# ==========================================
# 6. 이동 후 결합 관계 검사
# ==========================================

def transformed_snaps(part, position, matrix):

    result = []

    for s in snaps_by_part[part["instance_id"]]:

        local_p = np.array(s["local_position"])
        local_r = np.array(s["local_matrix"])

        result.append({
            **s,
            "position": (
                matrix @ local_p + position
            ).tolist(),
            "matrix": (
                matrix @ local_r
            ).tolist()
        })

    return result


def check_connections(part, position, matrix):

    pid = part["instance_id"]

    moved_snaps = transformed_snaps(
        part, position, matrix
    )

    matched = []
    used_fixed = set()

    for moving in moved_snaps:

        candidates = []

        for other_id, fixed_snaps in snaps_by_part.items():

            if other_id == pid:
                continue

            for fixed in fixed_snaps:

                if not compatible(moving, fixed):
                    continue

                distance = np.linalg.norm(
                    np.array(moving["position"])
                    - np.array(fixed["position"])
                )

                if distance > TOL:
                    continue

                sid = fixed["snap_id"]

                available = (
                    sid in free_ids
                    or mates.get(sid, set()) == {pid}
                )

                if not available or sid in used_fixed:
                    return None

                candidates.append(fixed)

        if len(candidates) > 1:
            return None

        if candidates:

            fixed = candidates[0]
            used_fixed.add(fixed["snap_id"])

            matched.append({
                "moving_snap": moving["snap_id"],
                "fixed_snap": fixed["snap_id"],
                "fixed_instance": fixed["instance_id"]
            })

    # 다른 부품과 결합하지 않으면 제외
    return matched if matched else None


# ==========================================
# 7. 형상 충돌 검사 V4
# ==========================================

CONTACT_TOL = 0.1
STUD_HEIGHT = 4.0
STUD_RADIUS = 6.25

geometry_rejections = Counter()


def world_triangles(part):

    triangles = load_triangles(
        resolve(part["part_id"])
    )

    return (
        triangles @ np.array(part["matrix"]).T
        + np.array(part["position"])
    )


def check_stud_contact(
    modified, other_part, lo, hi, snap_pairs
):

    for moving_snap, fixed_snap in snap_pairs:

        # 실제 수형 결합부 확인
        if moving_snap["gender"] == "M":
            male = moving_snap
            male_part = modified
            male_is_moving = True
        else:
            male = fixed_snap
            male_part = other_part
            male_is_moving = False

        origin = np.array(male["position"])
        direction = axis(male)

        direction = direction / np.linalg.norm(
            direction
        )

        # AABB 겹침 영역을 결합축에 투영
        center = (lo + hi) / 2
        half = (hi - lo) / 2

        projected_center = np.dot(
            center - origin, direction
        )

        projected_radius = np.dot(
            half, np.abs(direction)
        )

        lower = projected_center - projected_radius
        upper = projected_center + projected_radius

        # 돌기 높이 밖으로 겹치는 경우 제외
        if lower < -CONTACT_TOL:
            continue

        if upper > STUD_HEIGHT + CONTACT_TOL:
            continue

        # 동일한 결합면의 수형 결합점 확보
        allowed_studs = []

        for ms, fs in snap_pairs:

            candidate = ms if male_is_moving else fs

            if candidate["gender"] != "M":
                continue

            if np.dot(axis(candidate), direction) < 0.999:
                continue

            point = np.array(candidate["position"])

            plane_distance = abs(
                np.dot(point - origin, direction)
            )

            if plane_distance <= CONTACT_TOL:
                allowed_studs.append(point)

        if not allowed_studs:
            continue

        # 수형 부품의 실제 삼각형 형상
        triangles = world_triangles(male_part)

        tri_min = triangles.min(axis=1)
        tri_max = triangles.max(axis=1)

        # 실제 겹침 영역 주변 삼각형 선택
        nearby = (
            np.all(
                tri_max >= lo - CONTACT_TOL,
                axis=1
            )
            & np.all(
                tri_min <= hi + CONTACT_TOL,
                axis=1
            )
        )

        axial = (
            triangles - origin
        ) @ direction

        protruding = (
            axial.max(axis=1) > CONTACT_TOL
        )

        relevant = triangles[
            nearby & protruding
        ]

        if len(relevant) == 0:
            continue

        # 겹침 영역의 돌출 형상이
        # 실제로 매칭된 돌기 안에 위치하는지 검사
        valid = np.zeros(
            len(relevant), dtype=bool
        )

        for stud in allowed_studs:

            vectors = relevant - stud

            axial_distance = vectors @ direction

            radial = (
                vectors
                - axial_distance[..., None]
                * direction
            )

            radial_distance = np.linalg.norm(
                radial, axis=-1
            )

            inside_stud = np.all(
                radial_distance <= STUD_RADIUS,
                axis=1
            )

            valid |= inside_stud

        if np.all(valid):
            return True

    return False


def check_geometry(modified, matches):

    pid = modified["instance_id"]

    moved = build_instance(modified)

    moving_snaps = {
        s["snap_id"]: s
        for s in transformed_snaps(
            part_index[pid],
            np.array(modified["position"]),
            np.array(modified["matrix"])
        )
    }

    fixed_snaps = {
        s["snap_id"]: s
        for other_id, snaps in snaps_by_part.items()
        if other_id != pid
        for s in snaps
    }

    contact_pairs = defaultdict(list)

    for match in matches:

        contact_pairs[
            match["fixed_instance"]
        ].append((
            moving_snaps[match["moving_snap"]],
            fixed_snaps[match["fixed_snap"]]
        ))

    intersections = []

    for other_id, other in instances.items():

        if other_id == pid:
            continue

        lo = np.maximum(
            moved["min"], other["min"]
        )

        hi = np.minimum(
            moved["max"], other["max"]
        )

        overlap = hi - lo

        # 입체적으로 겹치지 않으면 통과
        if np.any(overlap <= 1e-6):
            continue

        other_part = part_index[other_id]

        pose = relative_pose(
            modified, other_part
        )

        hits = surface_hits(moved, other)

        # 기존 정상 배치라면 허용
        if pose in normal_templates:

            intersections.append({
                "other_instance": other_id,
                "surface_hits": len(hits),
                "method": "known_normal_pose"
            })

            continue

        # 새로운 겹침이지만 결합점이 없는 경우
        pairs = contact_pairs.get(other_id, [])

        if not pairs:

            reason = (
                "overlap_without_connection",
                modified["part_id"],
                other["part_id"]
            )

            geometry_rejections[reason] += 1

            return None

        # 돌기 결합 영역인지 검사
        if not check_stud_contact(
            modified, other_part, lo, hi, pairs
        ):

            reason = (
                "outside_stud_region",
                modified["part_id"],
                other["part_id"]
            )

            geometry_rejections[reason] += 1

            return None

        intersections.append({
            "other_instance": other_id,
            "surface_hits": len(hits),
            "method": "stud_contact_region"
        })

    return intersections


# ==========================================
# 8. 대칭 회전 검사
# ==========================================

def visible_shape_changed(original, modified):

    triangles = load_triangles(
        resolve(original["part_id"])
    )

    samples = np.concatenate([
        triangles.reshape(-1, 3),
        triangles.mean(axis=1)
    ])

    old_tree = instances[
        original["instance_id"]
    ]["tree"]

    new_tree = build_instance(modified)["tree"]

    def world_points(part):
        return (
            samples @ np.array(part["matrix"]).T
            + np.array(part["position"])
        )

    # 양방향으로 표면 거리 검사
    for points, tree in [
        (world_points(original), new_tree),
        (world_points(modified), old_tree)
    ]:

        for point in points:

            nearest = tree.find_nearest(
                Vector(point.tolist())
            )

            distance = nearest[3]

            if distance is None or distance > 0.1:
                return True

    return False


# ==========================================
# 9. 정상 상태 및 중복 오류 비교
# ==========================================

def signature(state):

    return tuple(sorted(
        (
            p["part_id"],
            str(p["color"]),
            tuple(np.round(p["position"], 4)),
            tuple(np.round(
                np.array(p["matrix"]).flatten(), 4
            ))
        )
        for p in state
    ))


normal_signatures = defaultdict(list)
for step in range(1, CFG["total_steps"] + 1):
    normal_signatures[signature(read_parts(step))].append(step)

generated_signatures = set()

counts = Counter()
rejected = Counter()


# ==========================================
# 10. 오류 MPD 및 JSON 저장
# ==========================================

source = (
    ROOT / "models" / "normal" / ASSEMBLY_ID
    / f"step_{STEP:03d}.mpd"
)

source_lines = source.read_text(
    encoding="utf-8-sig"
).splitlines()

file_headers = [
    i for i, line in enumerate(source_lines)
    if re.match(r"^0\s+FILE\s+", line.strip(), re.I)
]

first = file_headers[0]

end = (
    file_headers[1]
    if len(file_headers) > 1
    else len(source_lines)
)

# 기존 MPD의 작성자와 라이선스 정보 유지
header = [
    line for line in source_lines[first + 1:end]
    if line.startswith((
        "0 Name:",
        "0 Author:",
        "0 !LICENSE",
        "0 !LDRAW_ORG"
    ))
]

# 내장 DAT 및 다른 하위 모델 유지
dependencies = source_lines[end:]


def save_error(error_type, original, modified=None,
               matches=None, geometry=None, uncertainty=None):

    if counts[error_type] >= BUDGET[error_type]:
        return

    pid = original["instance_id"]

    state = [
        p for p in parts
        if p["instance_id"] != pid
    ]

    if modified is not None:
        state.append(modified)

    if not state:
        rejected["empty_model"] += 1
        return

    key = signature(state)

    matching_steps = normal_signatures.get(key, [])
    if matching_steps and error_type != "missing":
        rejected["same_as_normal_step"] += 1
        return
    if STEP in matching_steps:
        rejected["same_as_target_step"] += 1
        return

    if key in generated_signatures:
        rejected["duplicate"] += 1
        return

    generated_signatures.add(key)

    index = counts[error_type] + 1
    name = f"{error_type}_{index:03d}"

    folder = OUTPUT / name
    folder.mkdir(parents=True, exist_ok=True)

    lines = [
        source_lines[first],
        "0 Generated assembly error"
    ] + header

    # 하위 조립 모델을 펼쳐
    # 개별 부품의 절대 위치로 저장
    for part in state:

        values = (
            list(part["position"])
            + np.array(part["matrix"]).flatten().tolist()
        )

        transform = " ".join(
            f"{v:.8g}" for v in values
        )

        lines.append(
            f"1 {part['color']} {transform} "
            f"{part['part_id']}"
        )

    lines.append("0 NOFILE")
    lines.extend(dependencies)

    (folder / "model.mpd").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    def transform_info(part):

        if part is None:
            return None

        return {
            "position": part["position"],
            "matrix": part["matrix"]
        }

    metadata = {
        "product_id": PRODUCT_ID,
        "submodel": ASSEMBLY_ID,
        "target_step": STEP,
        "error_type": error_type,
        "instance_id": pid,
        "part_id": original["part_id"],
        "color": original["color"],
        "original_transform": transform_info(original),
        "modified_transform": transform_info(modified),
        "connections": matches or [],
        "geometry_checks": geometry or [],
        "validation_status": "candidate_uncertain" if uncertainty else "candidate_passed",
        "training_eligible": not bool(uncertainty),
        "uncertainty": uncertainty or [],
        "stage_condition_required": bool(matching_steps),
        "matches_normal_steps": matching_steps,
        "candidate_origin": "new" if pid not in previous_ids else "earlier",
        "verified": False
    }

    (folder / "label.json").write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    counts[error_type] += 1

    print(f"생성: {name} / {pid}")


# ==========================================
# 11. 오류 자동 생성
# ==========================================

# Deterministic new-first selection. Bounded older candidates keep pilot work manageable.
rng = np.random.default_rng(GEOMETRY_SEED)
older = [p for p in parts if p["instance_id"] in previous_ids]
new_order = [new_parts[int(i)] for i in rng.permutation(len(new_parts))]
old_order = [older[int(i)] for i in rng.permutation(len(older))]
# Prefer supported parts for the older candidate budget; keep some unknown parts for missing.
old_order.sort(key=lambda p: p["snap_status"] != "PARSED")
candidates = new_order + old_order[:32]

# Missing candidate generation is independent from transform generation.
# Reject known graph articulation; unknown support is review-only, not training data.
def removal_uncertainty(part):
    pid=part["instance_id"]
    neighbors=set(graph[pid])
    if neighbors:
        start=next(iter(neighbors)); seen={pid,start}; todo=[start]
        while todo:
            for other in graph[todo.pop()]:
                if other not in seen: seen.add(other); todo.append(other)
        if not neighbors.issubset(seen): return None
    reasons=[]
    if part["snap_status"] != "PARSED": reasons.append("uncertain_snaps")
    if not safe_to_remove(pid): reasons.append("unverified_support")
    return reasons

missing_review=[]
for part in candidates:
    if counts["missing"] >= BUDGET["missing"]: break
    reasons=removal_uncertainty(part)
    if reasons is None:
        rejected["missing_known_articulation"] += 1
    elif reasons:
        missing_review.append((part,reasons))
    else:
        save_error("missing",part)
# Fallback only when no verified candidate fills the budget; flagged review-only.
for part,reasons in missing_review:
    if counts["missing"] >= BUDGET["missing"]: break
    save_error("missing",part,uncertainty=reasons)

for part in candidates:
    if all(counts[k] >= BUDGET[k] for k in ("wrong_position","wrong_rotation")): break
    pid=part["instance_id"]
    if part["snap_status"] != "PARSED":
        rejected["uncertain_snaps"] += 1
        continue
    if not safe_to_remove(pid):
        rejected["structure_risk"] += 1
        continue
    original_p=np.array(part["position"])
    original_r=np.array(part["matrix"])

    # 11-2. 위치 오류
    positions = set()

    if counts["wrong_position"] < BUDGET["wrong_position"]:
        for moving in snaps_by_part[pid]:

            for other_id, fixed_snaps in snaps_by_part.items():

                if other_id == pid:
                    continue

                if part_index[other_id]["snap_status"] != "PARSED":
                    continue

                for fixed in fixed_snaps:

                    if not compatible(moving, fixed):
                        continue

                    # 결합점을 일치시키는 실제 이동 좌표
                    delta = (
                        np.array(fixed["position"])
                        - np.array(moving["position"])
                    )

                    distance = np.linalg.norm(delta)

                    if TOL < distance <= args.max_move:

                        positions.add(
                            tuple(np.round(original_p + delta, 6))
                        )

    for position in sorted(
        positions,
        key=lambda p: (
            np.linalg.norm(np.array(p) - original_p),
            p
        )
    ):

        if counts["wrong_position"] >= BUDGET["wrong_position"]:
            break

        position = np.array(position)

        modified = {
            **part,
            "position": position.tolist()
        }

        matches = check_connections(
            part, position, original_r
        )

        if matches is None:
            rejected["invalid_connection"] += 1
            continue

        geometry = check_geometry(modified, matches)

        if geometry is None:
            rejected["position_overlap"] += 1
            continue

        save_error(
            "wrong_position", part, modified,
            matches, geometry
        )

    # 11-3. 방향 오류
    for angle in [90, 180, 270]:

        if counts["wrong_rotation"] >= BUDGET["wrong_rotation"]:
            break

        theta = np.radians(angle)

        c = np.cos(theta)
        s = np.sin(theta)

        rotation = np.array([
            [c, 0, s],
            [0, 1, 0],
            [-s, 0, c]
        ])

        matrix = original_r @ rotation

        # In addition to rotating about the part origin, keep an original mated
        # snap fixed. A valid rotated brick can have a shifted local origin.
        pivot_positions = {tuple(np.round(original_p, 8))}
        for snap in snaps_by_part[pid]:
            if not mates.get(snap["snap_id"]): continue
            local = np.array(snap["local_position"])
            position = np.array(snap["position"]) - matrix @ local
            if np.linalg.norm(position-original_p) <= args.max_move:
                pivot_positions.add(tuple(np.round(position,8)))
        for position in sorted(pivot_positions, key=lambda p: (np.linalg.norm(np.array(p)-original_p),p))[:16]:
            if counts["wrong_rotation"] >= BUDGET["wrong_rotation"]: break
            position=np.array(position)
            modified={**part,"position":position.tolist(),"matrix":matrix.tolist()}
            matches=check_connections(part,position,matrix)
            if matches is None:
                rejected["invalid_rotation_connection"] += 1
                continue
            if not visible_shape_changed(part,modified):
                rejected["symmetric_rotation"] += 1
                continue
            geometry=check_geometry(modified,matches)
            if geometry is None:
                rejected["rotation_overlap"] += 1
                continue
            save_error("wrong_rotation",part,modified,matches,geometry)


# ==========================================
# 12. 결과 출력
# ==========================================

print("\n오류 생성 결과")
print("-" * 50)

for error_type in [
    "missing", "wrong_position", "wrong_rotation"
]:
    print(f"{error_type:25}: {counts[error_type]}")

print("-" * 50)
print(f"전체 생성: {sum(counts.values())}")

print("\n자동 제외 사유")

for reason, count in rejected.items():
    print(f"{reason:30}: {count}")

summary = {
    "step": STEP,
    "generated": {k: counts[k] for k in BUDGET},
    "budget": BUDGET,
    "geometry_seed": GEOMETRY_SEED,
    "rejected": dict(rejected),
    "candidate_pool": {"new": len(new_order), "earlier_considered": min(len(old_order),32), "earlier_total": len(old_order)},
    "review_only": sum(1 for p in OUTPUT.glob("*/label.json") if read_json(p).get("training_eligible") is False)
}

(OUTPUT / "summary.json").write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8"
)

print(f"\n저장 경로: {OUTPUT}")

print("\n형상 검사 상세 탈락 사유")
print("-" * 60)

for reason, count in geometry_rejections.most_common(20):

    error, moving_part, fixed_part = reason

    print(
        f"{error:30} "
        f"{moving_part:15} "
        f"{fixed_part:15} "
        f"{count}"
    )