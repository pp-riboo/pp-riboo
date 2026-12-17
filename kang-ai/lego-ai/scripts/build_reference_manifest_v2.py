
import csv
import json
import math
import statistics

from collections import defaultdict, Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

SOURCE_DIR = ROOT / "dataset" / "manifests_v2"

OUTPUT_DIR = ROOT / "dataset" / "manifests_reference_v2"

SPLITS = ["train", "val", "test"]

EXPECTED_COUNTS = {
    "train": 2820,
    "val": 600,
    "test": 604,
}

CLASS_NAMES = [
    "normal",
    "missing",
    "wrong_position",
    "wrong_rotation",
]


REFERENCE_FIELDS = [
    "reference_rgb_path",
    "reference_annotation_path",
    "reference_instance_mask_path",
    "reference_object_mask_path",
    "reference_pair_id",
    "reference_group_id",
    "reference_angle_deg",
    "reference_distance_ratio",
    "reference_same_group",
    "paired_normal_annotation_path",
    "paired_normal_target_mask_path",
    "paired_normal_instance_mask_path",
]


# ==================================================
# 1. CSV 및 Annotation 로딩
# ==================================================

def load_manifest(split):

    path = SOURCE_DIR / f"{split}_images.csv"

    with open(path, newline="") as f:

        reader = csv.DictReader(f)

        rows = list(reader)

        fields = list(reader.fieldnames)

    assert len(rows) == EXPECTED_COUNTS[split]

    assert all(
        r["split"] == split
        for r in rows
    )

    assert all(
        r["quality_status"] == "usable"
        for r in rows
    )

    return rows, fields


def load_annotation(row):

    path = ROOT / row["annotation_path"]

    with open(path) as f:
        return json.load(f)


def step_key(row):

    return (
        row["product_id"],
        row["submodel"],
        int(row["step"]),
    )


# ==================================================
# 2. 카메라 방향 및 거리 계산
# ==================================================

def get_camera_info(annotation):

    camera = annotation["camera"]

    location = camera["location"]
    target = camera["target"]

    vector = [
        location[i] - target[i]
        for i in range(3)
    ]

    distance = math.sqrt(
        sum(v * v for v in vector)
    )

    assert math.isfinite(distance)
    assert distance > 0

    direction = [
        v / distance
        for v in vector
    ]

    return {
        "direction": direction,
        "distance": distance,
    }


def camera_angle(camera_a, camera_b):

    a = camera_a["direction"]
    b = camera_b["direction"]

    dot = sum(
        a[i] * b[i]
        for i in range(3)
    )

    # 부동소수점 오차 방지
    dot = max(-1.0, min(1.0, dot))

    return math.degrees(
        math.acos(dot)
    )


def camera_distance_ratio(camera_a, camera_b):

    a = camera_a["distance"]
    b = camera_b["distance"]

    return max(a, b) / min(a, b)


def camera_score(camera_a, camera_b):

    angle = camera_angle(
        camera_a,
        camera_b,
    )

    ratio = camera_distance_ratio(
        camera_a,
        camera_b,
    )

    # 촬영 방향을 우선하되 거리 차이도 고려
    score = angle + 20.0 * math.log(ratio)

    return score, angle, ratio


# ==================================================
# 3. Reference 이미지 선택
# ==================================================

def select_reference(
    query_normal,
    candidates,
    camera_cache,
):

    query_camera = camera_cache[
        query_normal["rgb_path"]
    ]

    valid_candidates = []

    for candidate in candidates:

        # 검사 이미지와 완전히 같은 Pair 제외
        if (
            candidate["pair_id"]
            == query_normal["pair_id"]
        ):
            continue

        if (
            candidate["rgb_path"]
            == query_normal["rgb_path"]
        ):
            continue

        candidate_camera = camera_cache[
            candidate["rgb_path"]
        ]

        score, angle, ratio = camera_score(
            query_camera,
            candidate_camera,
        )

        valid_candidates.append({
            "row": candidate,
            "score": score,
            "angle": angle,
            "distance_ratio": ratio,
        })

    if not valid_candidates:

        raise RuntimeError(
            "No independent reference found: "
            + query_normal["pair_id"]
        )

    # 점수가 같더라도 항상 동일한 결과 선택
    best = min(
        valid_candidates,
        key=lambda x: (
            x["score"],
            x["row"]["rgb_path"],
        ),
    )

    return best


# ==================================================
# 4. Split별 Reference Manifest 생성
# ==================================================

def build_split(split):

    rows, fields = load_manifest(split)

    pairs = defaultdict(list)

    normal_by_step = defaultdict(list)

    camera_cache = {}

    # ----------------------------------------------
    # Pair 그룹화 및 정상 이미지 검색 인덱스 생성
    # ----------------------------------------------

    for row in rows:

        pairs[row["pair_id"]].append(row)

        if row["class_name"] == "normal":

            normal_by_step[
                step_key(row)
            ].append(row)

            annotation = load_annotation(row)

            camera_cache[row["rgb_path"]] = (
                get_camera_info(annotation)
            )

    output_rows = []

    angles = []
    distance_ratios = []

    same_group_count = 0
    different_group_count = 0

    reference_usage = Counter()

    # ----------------------------------------------
    # 각 정상·오류 Pair에 공통 Reference 할당
    # ----------------------------------------------

    for pair_id, members in sorted(pairs.items()):

        assert len(members) == 2, pair_id

        normals = [
            r for r in members
            if r["class_name"] == "normal"
        ]

        errors = [
            r for r in members
            if r["class_name"] != "normal"
        ]

        assert len(normals) == 1, pair_id
        assert len(errors) == 1, pair_id

        normal = normals[0]
        error = errors[0]

        assert step_key(normal) == step_key(error)

        assert (
            normal["group_id"]
            == error["group_id"]
        )

        # 정상·오류 이미지의 카메라 일치 여부 확인
        normal_camera = camera_cache[
            normal["rgb_path"]
        ]

        error_camera = get_camera_info(
            load_annotation(error)
        )

        assert camera_angle(
            normal_camera,
            error_camera,
        ) < 0.01, pair_id

        assert camera_distance_ratio(
            normal_camera,
            error_camera,
        ) < 1.001, pair_id

        # 같은 제품 및 조립 단계의 정상 이미지
        candidates = normal_by_step[
            step_key(normal)
        ]

        selected = select_reference(
            normal,
            candidates,
            camera_cache,
        )

        reference = selected["row"]

        angle = selected["angle"]

        ratio = selected["distance_ratio"]

        same_group = (
            normal["group_id"]
            == reference["group_id"]
        )

        angles.append(angle)

        distance_ratios.append(ratio)

        reference_usage[
            reference["rgb_path"]
        ] += 1

        if same_group:
            same_group_count += 1
        else:
            different_group_count += 1

        # 두 검사 이미지에 완전히 동일한 Reference
        for query in [normal, error]:

            assert query["split"] == reference["split"]

            assert step_key(query) == step_key(reference)

            assert (
                query["pair_id"]
                != reference["pair_id"]
            )

            assert (
                query["rgb_path"]
                != reference["rgb_path"]
            )

            new_row = dict(query)

            new_row.update({

                "reference_rgb_path":
                    reference["rgb_path"],

                "reference_annotation_path":
                    reference["annotation_path"],

                "reference_instance_mask_path":
                    reference["instance_mask_path"],

                "reference_object_mask_path":
                    reference["object_mask_path"],

                "reference_pair_id":
                    reference["pair_id"],

                "reference_group_id":
                    reference["group_id"],

                "reference_angle_deg":
                    round(angle, 6),

                "reference_distance_ratio":
                    round(ratio, 6),

                "reference_same_group":
                    int(same_group),

                # Localization 학습용 정답 정보
                # Reference 입력 이미지와는 별개
                "paired_normal_annotation_path":
                    normal["annotation_path"],

                "paired_normal_target_mask_path":
                    normal["target_mask_path"],

                "paired_normal_instance_mask_path":
                    normal["instance_mask_path"],
            })

            output_rows.append(new_row)

    # ----------------------------------------------
    # 생성 결과 검증
    # ----------------------------------------------

    assert len(output_rows) == len(rows)

    source_paths = {
        r["rgb_path"] for r in rows
    }

    output_paths = {
        r["rgb_path"] for r in output_rows
    }

    assert source_paths == output_paths

    source_counts = Counter(
        r["class_name"] for r in rows
    )

    output_counts = Counter(
        r["class_name"] for r in output_rows
    )

    assert source_counts == output_counts

    normal_paths = {
        r["rgb_path"] for r in rows
        if r["class_name"] == "normal"
    }

    for row in output_rows:

        assert (
            row["reference_rgb_path"]
            in normal_paths
        )

        assert (
            ROOT / row["reference_rgb_path"]
        ).is_file()

    sorted_angles = sorted(angles)

    p95_index = max(
        0,
        math.ceil(len(sorted_angles) * 0.95) - 1,
    )

    report = {
        "split": split,
        "query_images": len(output_rows),
        "source_pairs": len(pairs),

        "class_counts": {
            name: output_counts[name]
            for name in CLASS_NAMES
        },

        "unique_references": len(reference_usage),

        "max_reference_reuse": max(
            reference_usage.values()
        ),

        "same_group_references":
            same_group_count,

        "different_group_references":
            different_group_count,

        "camera_angle": {
            "mean": statistics.mean(angles),
            "median": statistics.median(angles),
            "p95": sorted_angles[p95_index],
            "max": max(angles),

            "within_5_deg": sum(
                a <= 5 for a in angles
            ),

            "within_10_deg": sum(
                a <= 10 for a in angles
            ),

            "within_15_deg": sum(
                a <= 15 for a in angles
            ),

            "over_30_deg": sum(
                a > 30 for a in angles
            ),
        },

        "camera_distance_ratio": {
            "mean": statistics.mean(distance_ratios),
            "max": max(distance_ratios),
        },

        "self_reference_count": 0,
        "cross_split_reference_count": 0,

        "status": "PASS",
    }

    return output_rows, fields + REFERENCE_FIELDS, report


# ==================================================
# 5. Split 간 데이터 누출 검사
# ==================================================

def validate_split_isolation(all_rows):

    for i, split_a in enumerate(SPLITS):

        paths_a = {
            path
            for r in all_rows[split_a]
            for path in [
                r["rgb_path"],
                r["reference_rgb_path"],
            ]
        }

        for split_b in SPLITS[i + 1:]:

            paths_b = {
                path
                for r in all_rows[split_b]
                for path in [
                    r["rgb_path"],
                    r["reference_rgb_path"],
                ]
            }

            overlap = paths_a & paths_b

            assert not overlap, (
                f"Data leakage: {split_a}/{split_b}"
            )


# ==================================================
# 6. 결과 저장
# ==================================================

def main():

    if OUTPUT_DIR.exists():

        raise FileExistsError(
            f"Output already exists: {OUTPUT_DIR}"
        )

    all_rows = {}
    all_fields = {}
    all_reports = {}

    for split in SPLITS:

        print("=" * 60)
        print("Building split:", split)

        rows, fields, report = build_split(split)

        all_rows[split] = rows
        all_fields[split] = fields
        all_reports[split] = report

        print(json.dumps(
            report,
            indent=2,
        ))

    validate_split_isolation(all_rows)

    print()
    print("Cross-split isolation: PASS")

    OUTPUT_DIR.mkdir(parents=True)

    for split in SPLITS:

        output_path = (
            OUTPUT_DIR
            / f"{split}_reference.csv"
        )

        with open(
            output_path,
            "w",
            newline="",
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=all_fields[split],
            )

            writer.writeheader()

            writer.writerows(
                all_rows[split]
            )

        print("Saved:", output_path)

    report_path = (
        OUTPUT_DIR
        / "reference_manifest_report.json"
    )

    report = {
        "version": "reference_v2",

        "selection_method":
            "camera_direction_distance_nearest",

        "same_pair_excluded": True,

        "shared_reference_per_pair": True,

        "cross_split_isolation": "PASS",

        "splits": all_reports,

        "total_query_images": sum(
            len(rows)
            for rows in all_rows.values()
        ),

        "status": "PASS",
    }

    with open(report_path, "w") as f:

        json.dump(
            report,
            f,
            indent=2,
        )

    print()
    print("=" * 60)
    print("REFERENCE MANIFEST COMPLETE")
    print("=" * 60)

    print(
        "Total query images:",
        report["total_query_images"],
    )

    print("Report:", report_path)
    print("Final status: PASS")


if __name__ == "__main__":

    main()
