
from pathlib import Path
from collections import defaultdict
import argparse
import json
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
args = parser.parse_args()

INPUT = (
    ROOT / "assets" / "parsed_snaps"
    / f"{ASSEMBLY_ID}_step_{args.step:03d}_snaps.json"
)

OUTPUT = ROOT / "assets" / "connectivity"
OUTPUT.mkdir(parents=True, exist_ok=True)

parts = json.loads(INPUT.read_text(encoding="utf-8"))

# 결합점 위치 및 방향 허용 오차
POSITION_TOLERANCE = 0.05
DIRECTION_THRESHOLD = 0.999


# 1. 결합점 방향 추출
def get_axis(snap):
    matrix = np.array(snap["matrix"])
    return -matrix[:, 1]


# 2. 중복 결합점 제거
def snap_key(snap):

    return (
        snap["gender"],
        " ".join(snap["secs"].split()),
        tuple(np.round(snap["position"], 6)),
        tuple(np.round(get_axis(snap), 6)),
        snap["group"],
        snap["caps"],
        snap["center"],
        snap["slide"]
    )


unique_snaps = []
duplicate_count = 0

for part in parts:

    seen = set()

    for snap in part["snaps"]:

        key = snap_key(snap)

        if key in seen:
            duplicate_count += 1
            continue

        seen.add(key)

        unique_snaps.append({
            **snap,
            "instance_id": part["instance_id"],
            "part_id": part["part_id"],
            "snap_status": part["snap_status"]
        })


# 3. 일반적인 돌기 결합부 확인
def is_supported(snap):

    if snap["type"] != "CYL":
        return False

    if snap["group"] != "":
        return False

    if snap["caps"] != "one":
        return False

    if snap["center"] != "false":
        return False

    if snap["slide"] != "false":
        return False

    secs = snap["secs"].split()

    if snap["gender"] == "M":
        return secs == ["R", "6", "4"]

    if snap["gender"] == "F":
        return secs in [
            ["R", "6", "4"],
            ["S", "6", "4"]
        ]

    return False


supported = [
    s for s in unique_snaps
    if is_supported(s)
]

unsupported = [
    s for s in unique_snaps
    if not is_supported(s)
]

male_snaps = [
    s for s in supported
    if s["gender"] == "M"
]

female_snaps = [
    s for s in supported
    if s["gender"] == "F"
]


# 4. 결합 가능 조건 검사
def is_matching(male, female):

    # 동일 부품 내부의 결합은 제외
    if male["instance_id"] == female["instance_id"]:
        return False

    male_pos = np.array(male["position"])
    female_pos = np.array(female["position"])

    distance = np.linalg.norm(
        male_pos - female_pos
    )

    if distance > POSITION_TOLERANCE:
        return False

    male_axis = get_axis(male)
    female_axis = get_axis(female)

    alignment = np.dot(
        male_axis, female_axis
    )

    if alignment < DIRECTION_THRESHOLD:
        return False

    return True


# 5. 결합점 쌍 탐색
matches = []

for male in male_snaps:

    for female in female_snaps:

        if not is_matching(male, female):
            continue

        matches.append({
            "male_instance": male["instance_id"],
            "female_instance": female["instance_id"],
            "male_part": male["part_id"],
            "female_part": female["part_id"],
            "male_snap": male["snap_id"],
            "female_snap": female["snap_id"],
            "position": male["position"]
        })


# 6. 결합점별 매칭 상태 확인
snap_matches = defaultdict(list)

for match in matches:

    snap_matches[match["male_snap"]].append(match)
    snap_matches[match["female_snap"]].append(match)

matched_ids = set(snap_matches)

ambiguous_ids = {
    snap_id
    for snap_id, items in snap_matches.items()
    if len(items) > 1
}

for match in matches:

    match["ambiguous"] = (
        match["male_snap"] in ambiguous_ids
        or match["female_snap"] in ambiguous_ids
    )


# 7. 부품 간 연결 관계 구축
edges = defaultdict(list)

for match in matches:

    if match["ambiguous"]:
        continue

    key = tuple(sorted([
        match["male_instance"],
        match["female_instance"]
    ]))

    edges[key].append(match)

connections = []

for (part_a, part_b), items in edges.items():

    connections.append({
        "part_a": part_a,
        "part_b": part_b,
        "connection_count": len(items),
        "matches": items
    })


# 8. 연결 관계 그래프 생성
graph = {
    p["instance_id"]: []
    for p in parts
}

for connection in connections:

    a = connection["part_a"]
    b = connection["part_b"]

    graph[a].append(b)
    graph[b].append(a)


# 9. 미매칭 결합점 저장
# 미매칭은 실제 빈 결합점을 의미하지 않음
unmatched = [
    s for s in supported
    if s["snap_id"] not in matched_ids
]

unresolved_parts = [
    p["instance_id"]
    for p in parts
    if not graph[p["instance_id"]]
]


# 10. 결과 정리
result = {
    "product_id": PRODUCT_ID,
    "submodel": ASSEMBLY_ID,
    "step": args.step,
    "summary": {
        "total_parts": len(parts),
        "original_snaps": sum(
            len(p["snaps"]) for p in parts
        ),
        "duplicate_snaps": duplicate_count,
        "unique_snaps": len(unique_snaps),
        "supported_snaps": len(supported),
        "unsupported_snaps": len(unsupported),
        "match_count": len(matches),
        "matched_snap_count": len(matched_ids),
        "ambiguous_snap_count": len(ambiguous_ids),
        "unmatched_snap_count": len(unmatched),
        "part_connection_count": len(connections),
        "connected_parts": sum(
            bool(v) for v in graph.values()
        ),
        "unresolved_parts": len(unresolved_parts)
    },
    "connections": connections,
    "graph": graph,
    "unmatched_snaps": unmatched,
    "unsupported_snaps": unsupported,
    "unresolved_parts": unresolved_parts
}

output_file = (
    OUTPUT / f"{ASSEMBLY_ID}_step_{args.step:03d}_connections.json"
)

output_file.write_text(
    json.dumps(
        result, indent=4, ensure_ascii=False
    ),
    encoding="utf-8"
)


# 11. 결과 출력
print("\n결합 관계 분석 완료")
print("-" * 50)

for key, value in result["summary"].items():
    print(f"{key:25}: {value}")

print("-" * 50)
print(f"저장 완료: {output_file}")
