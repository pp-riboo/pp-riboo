
import json
import sys
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image


# ==================================================
# 1. 기본 설정
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "dataset" / "train_v2"
ERROR_MODELS = ROOT / "models" / "errors_v4" / "truck"

REPORT_DIR = ROOT / "results" / "validation"

VIEWS = 20
RESOLUTION = (512, 512)
SAMPLES = 32

EXPECTED_GROUPS = 115

REQUIRED_FILES = (
    "rgb.png",
    "instance_mask.png",
    "instance_visual.png",
    "object_mask.png",
    "target_mask.png",
    "annotation.json",
)

C = np.array([
    [1, 0, 0],
    [0, 0, 1],
    [0, -1, 0],
])

ERRORS = []
STATS = Counter()


# ==================================================
# 2. 공통 함수
# ==================================================

def check(condition, path, message):
    STATS["total_checks"] += 1

    if not condition:
        ERRORS.append({
            "path": str(path),
            "message": message,
        })
        STATS["failed_checks"] += 1
        return False

    STATS["passed_checks"] += 1
    return True


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_png(path):
    with Image.open(path) as img:
        if img.format != "PNG":
            raise ValueError(f"Not PNG: {path}")

        return np.array(img)


def equal_numeric(a, b, atol=1e-6):
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)

    return (
        a.shape == b.shape
        and np.allclose(a, b, atol=atol, rtol=0)
    )


def equal_nested(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return (
            a.keys() == b.keys()
            and all(equal_nested(a[k], b[k]) for k in a)
        )

    if isinstance(a, list) and isinstance(b, list):
        return (
            len(a) == len(b)
            and all(equal_nested(x, y) for x, y in zip(a, b))
        )

    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) == type(b) and a == b

    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return bool(np.isclose(a, b, atol=1e-6, rtol=0))

    return a == b


def bbox_from_mask(mask):
    ys, xs = np.where(mask)

    if len(xs) == 0:
        return None

    return [
        int(xs.min()),
        int(ys.min()),
        int(xs.max() - xs.min() + 1),
        int(ys.max() - ys.min() + 1),
    ]


def is_binary(mask):
    return (
        np.all(np.isin(mask, [0, 1]))
        or np.all(np.isin(mask, [0, 255]))
    )


def check_transform(part, transform, path):
    check(
        equal_numeric(
            part["ldraw_position"],
            transform["position"],
        ),
        path,
        "LDraw position mismatch",
    )

    check(
        equal_numeric(
            part["ldraw_matrix"],
            transform["matrix"],
            atol=1e-4,
        ),
        path,
        "LDraw rotation mismatch",
    )


def check_world_matrix(part, path):
    position = np.asarray(
        part["ldraw_position"], dtype=float
    ).reshape(3)

    matrix = np.asarray(
        part["ldraw_matrix"], dtype=float
    ).reshape(3, 3)

    world = np.asarray(
        part["world_matrix"], dtype=float
    ).reshape(4, 4)

    expected_position = 0.0004 * (C @ position)
    expected_rotation = C @ matrix

    check(
        equal_numeric(world[:3, 3], expected_position),
        path,
        "Blender world position mismatch",
    )

    check(
        equal_numeric(
            world[:3, :3],
            expected_rotation,
            atol=1e-4,
        ),
        path,
        "Blender world rotation mismatch",
    )

    check(
        equal_numeric(world[3], [0, 0, 0, 1]),
        path,
        "Invalid homogeneous matrix",
    )


# ==================================================
# 3. 이미지 및 Annotation 검증
# ==================================================

def validate_view(path, variant, row, label, view):

    STATS["checked_views"] += 1
    before = len(ERRORS)

    try:
        result = [
            check(
                (path / name).is_file(),
                path,
                f"Missing file: {name}",
            )
            for name in REQUIRED_FILES
        ]

        if not all(result):
            return None

        ann = load_json(path / "annotation.json")

        rgb = load_png(path / "rgb.png")
        instance = load_png(path / "instance_mask.png")
        visual = load_png(path / "instance_visual.png")
        obj = load_png(path / "object_mask.png")
        target = load_png(path / "target_mask.png")

        # ------------------------------------------
        # 이미지 크기 및 자료형
        # ------------------------------------------

        check(
            rgb.shape == (512, 512, 3),
            path,
            "Invalid RGB shape",
        )

        check(
            rgb.dtype == np.uint8,
            path,
            "Invalid RGB dtype",
        )

        mask_shapes_valid = True

        for name, mask in (
            ("instance", instance),
            ("object", obj),
            ("target", target),
        ):
            valid = check(
                mask.shape == (512, 512),
                path,
                f"Invalid {name} mask shape",
            )
            mask_shapes_valid &= valid

        check(
            visual.shape[:2] == (512, 512)
            and visual.ndim == 3
            and visual.shape[2] in (3, 4),
            path,
            "Invalid instance visualization shape",
        )

        # PNG 헤더에서 실제 비트 깊이 확인
        with open(path / "instance_mask.png", "rb") as f:
            header = f.read(26)

        check(
            len(header) == 26
            and header[24] == 16
            and header[25] == 0,
            path,
            "Instance mask is not 16-bit grayscale PNG",
        )

        instance_valid = check(
            np.issubdtype(instance.dtype, np.integer)
            and int(instance.min()) >= 0
            and int(instance.max()) <= 65535,
            path,
            "Invalid instance mask values",
        )

        if not mask_shapes_valid or not instance_valid:
            return None

        check(is_binary(obj), path, "Object mask is not binary")
        check(is_binary(target), path, "Target mask is not binary")

        # ------------------------------------------
        # Annotation 기본 정보
        # ------------------------------------------

        group = row["group_id"]
        error_type = row["error_type"]
        seed = row["seed"]

        expected_pair = (
            f"{group}/seed_{seed}/view_{view:04d}"
        )

        expected_state = (
            group.split("/")[0]
            if variant == "normal"
            else group
        )

        expected_fields = {
            "product_id": "31146",
            "submodel": "truck",
            "target_step": row["step"],
            "variant": variant,
            "state_id": expected_state,
            "pair_id": expected_pair,
            "reference_error": error_type,
            "error_type": (
                "normal" if variant == "normal"
                else error_type
            ),
            "resolution": list(RESOLUTION),
            "target_instance_id": label["instance_id"],
        }

        for key, value in expected_fields.items():
            check(
                ann[key] == value,
                path,
                f"Annotation mismatch: {key}",
            )

        check(
            ann["environment"]["seed"] == seed,
            path,
            "Seed mismatch",
        )

        check(
            ann["environment"]["render_samples"] == SAMPLES,
            path,
            "Render samples mismatch",
        )

        check(
            ann["camera"]["view"] == view,
            path,
            "Camera view mismatch",
        )

        check(
            ann["source_error_label"] == label,
            path,
            "Original error label mismatch",
        )

        # ------------------------------------------
        # Instance ID 및 Mask ID
        # ------------------------------------------

        parts = ann["parts"]
        mapping = ann["instance_id_mapping"]

        ids = [p["instance_id"] for p in parts]
        mask_ids = [p["mask_id"] for p in parts]

        check(
            len(ids) == len(set(ids)),
            path,
            "Duplicate instance ID",
        )

        check(
            len(mask_ids) == len(set(mask_ids)),
            path,
            "Duplicate mask ID",
        )

        check(
            len(mapping.values()) == len(set(mapping.values())),
            path,
            "Duplicate instance in ID mapping",
        )

        for key in mapping:
            check(
                1 <= int(key) <= 65535,
                path,
                f"Invalid mapping ID: {key}",
            )

        present_mask_ids = set(np.unique(instance).tolist())
        present_mask_ids.discard(0)

        check(
            present_mask_ids.issubset(set(mask_ids)),
            path,
            "Unknown instance mask ID",
        )

        by_id = {
            p["instance_id"]: p
            for p in parts
        }

        target_id = ann["target_instance_id"]
        target_mask_id = ann["target_mask_id"]

        check(
            mapping.get(str(target_mask_id)) == target_id,
            path,
            "Target ID mapping mismatch",
        )

        expected_ids = set(mapping.values())

        if variant == "error" and error_type == "missing":
            expected_ids.discard(target_id)

        check(
            set(ids) == expected_ids,
            path,
            "Part list and instance mapping mismatch",
        )

        # ------------------------------------------
        # 전체 Object Mask 및 Target Mask
        # ------------------------------------------

        expected_object = instance > 0
        expected_target = instance == target_mask_id

        check(
            np.array_equal(obj > 0, expected_object),
            path,
            "Object mask mismatch",
        )

        check(
            np.array_equal(target > 0, expected_target),
            path,
            "Target mask mismatch",
        )

        check(
            ann["object_bbox_xywh"]
            == bbox_from_mask(expected_object),
            path,
            "Object bbox mismatch",
        )

        check(
            ann["target_bbox_xywh"]
            == bbox_from_mask(expected_target),
            path,
            "Target bbox mismatch",
        )

        check(
            ann["target_visible_pixels"]
            == int(np.count_nonzero(expected_target)),
            path,
            "Target pixel count mismatch",
        )

        # ------------------------------------------
        # 부품별 Mask 및 Bounding Box
        # ------------------------------------------

        # 모든 가시 픽셀의 좌표를 한 번만 추출
        ys, xs = np.nonzero(instance)
        pixel_ids = instance[ys, xs].astype(np.int64)

        n = int(instance.max()) + 1

        counts = np.bincount(pixel_ids, minlength=n)

        xmin = np.full(n, 512, dtype=np.int32)
        ymin = np.full(n, 512, dtype=np.int32)
        xmax = np.full(n, -1, dtype=np.int32)
        ymax = np.full(n, -1, dtype=np.int32)

        np.minimum.at(xmin, pixel_ids, xs)
        np.minimum.at(ymin, pixel_ids, ys)
        np.maximum.at(xmax, pixel_ids, xs)
        np.maximum.at(ymax, pixel_ids, ys)

        for part in parts:
            mid = part["mask_id"]
            iid = part["instance_id"]

            check(
                isinstance(mid, int)
                and 1 <= mid <= 65535,
                path,
                f"Invalid mask ID: {iid}",
            )

            check(
                mapping.get(str(mid)) == iid,
                path,
                f"Instance mapping mismatch: {iid}",
            )

            count = (
                int(counts[mid])
                if 0 < mid < n
                else 0
            )

            bbox = None

            if count > 0:
                bbox = [
                    int(xmin[mid]),
                    int(ymin[mid]),
                    int(xmax[mid] - xmin[mid] + 1),
                    int(ymax[mid] - ymin[mid] + 1),
                ]

            check(
                part["visible_pixels"] == count,
                path,
                f"Visible pixel mismatch: {iid}",
            )

            check(
                part["visible"] == (count > 0),
                path,
                f"Visibility flag mismatch: {iid}",
            )

            check(
                part["bbox_xywh"] == bbox,
                path,
                f"Part bbox mismatch: {iid}",
            )

            expected_error = (
                variant == "error"
                and error_type != "missing"
                and iid == target_id
            )

            check(
                part["is_error"] == expected_error,
                path,
                f"Error flag mismatch: {iid}",
            )

            check_world_matrix(part, path)

        # ------------------------------------------
        # 오류 대상 부품 검증
        # ------------------------------------------

        if variant == "error" and error_type == "missing":

            check(
                target_id not in by_id,
                path,
                "Missing part still exists",
            )

            check(
                not expected_target.any(),
                path,
                "Missing target mask is not empty",
            )

        else:

            if check(
                target_id in by_id,
                path,
                "Target part does not exist",
            ):
                part = by_id[target_id]

                check(
                    part["part_id"] == label["part_id"],
                    path,
                    "Target part ID mismatch",
                )

                check(
                    str(part["color"]) == str(label["color"]),
                    path,
                    "Target part color mismatch",
                )

                check(
                    part["mask_id"] == target_mask_id,
                    path,
                    "Target part mask ID mismatch",
                )

                transform = (
                    label["original_transform"]
                    if variant == "normal"
                    else label["modified_transform"]
                )

                check_transform(part, transform, path)

        STATS[f"class_{ann['error_type']}"] += 1

        return ann

    except Exception as e:
        check(
            False,
            path,
            f"{type(e).__name__}: {e}",
        )
        return None

    finally:
        if len(ERRORS) == before:
            STATS["passed_views"] += 1
        else:
            STATS["failed_views"] += 1


# ==================================================
# 4. 정상 / 오류 Pair 검증
# ==================================================

def validate_pair(normal, error, path, label):

    STATS["checked_pairs"] += 1
    before = len(ERRORS)

    try:
        if normal is None or error is None:
            check(False, path, "Incomplete pair")
            return

        for key in (
            "pair_id",
            "product_id",
            "submodel",
            "target_step",
            "resolution",
            "target_instance_id",
            "target_mask_id",
            "reference_error",
            "instance_id_mapping",
            "source_error_label",
            "camera",
            "environment",
        ):
            check(
                equal_nested(normal[key], error[key]),
                path,
                f"Pair mismatch: {key}",
            )

        n_parts = {
            p["instance_id"]: p
            for p in normal["parts"]
        }

        e_parts = {
            p["instance_id"]: p
            for p in error["parts"]
        }

        target_id = label["instance_id"]
        error_type = label["error_type"]

        expected_ids = set(n_parts)

        if error_type == "missing":
            expected_ids.discard(target_id)

        check(
            set(e_parts) == expected_ids,
            path,
            "Pair part list mismatch",
        )

        # 오류 대상 외 모든 부품 비교
        for iid in set(n_parts) & set(e_parts):

            n = n_parts[iid]
            e = e_parts[iid]

            for key in ("part_id", "color", "mask_id"):
                check(
                    n[key] == e[key],
                    path,
                    f"Part {key} changed: {iid}",
                )

            if iid == target_id:
                continue

            for key in (
                "world_matrix",
                "ldraw_position",
                "ldraw_matrix",
            ):
                check(
                    equal_numeric(
                        n[key], e[key],
                        atol=1e-6,
                    ),
                    path,
                    f"Non-target {key} changed: {iid}",
                )

        # 오류에 해당하는 Transform이 실제로 변경됐는지
        if error_type != "missing":

            n = n_parts[target_id]
            e = e_parts[target_id]

            if error_type == "wrong_position":
                check(
                    not equal_numeric(
                        n["ldraw_position"],
                        e["ldraw_position"],
                    ),
                    path,
                    "Position was not changed",
                )

            elif error_type == "wrong_rotation":
                check(
                    not equal_numeric(
                        n["ldraw_matrix"],
                        e["ldraw_matrix"],
                    ),
                    path,
                    "Rotation was not changed",
                )

    except Exception as e:
        check(
            False,
            path,
            f"Pair validation exception: {e}",
        )

    finally:
        if len(ERRORS) == before:
            STATS["passed_pairs"] += 1
        else:
            STATS["failed_pairs"] += 1


# ==================================================
# 5. 전체 데이터셋 검증
# ==================================================

def main():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATASET.is_dir() or not ERROR_MODELS.is_dir():
        raise FileNotFoundError(
            "Dataset or error model directory not found"
        )

    summary = load_json(DATASET / "render_summary.json")

    label_paths = sorted(
        ERROR_MODELS.glob("step_*/*/label.json")
    )

    labels = {
        p.parent.relative_to(ERROR_MODELS).as_posix(): p
        for p in label_paths
    }

    rows = {
        row["group_id"]: row
        for row in summary
    }

    check(
        len(label_paths) == EXPECTED_GROUPS,
        ERROR_MODELS,
        "Unexpected number of source labels",
    )

    check(
        len(summary) == EXPECTED_GROUPS,
        DATASET,
        "Unexpected summary count",
    )

    check(
        len(rows) == len(summary),
        DATASET,
        "Duplicate group in render summary",
    )

    check(
        set(labels) == set(rows),
        DATASET,
        "Source labels and render summary groups differ",
    )

    check(
        len({row["seed"] for row in summary}) == len(summary),
        DATASET,
        "Duplicate group seed",
    )

    expected_classes = {
        "missing": 37,
        "wrong_position": 50,
        "wrong_rotation": 28,
    }

    check(
        Counter(row["error_type"] for row in summary)
        == expected_classes,
        DATASET,
        "Unexpected error class distribution",
    )

    print("=" * 60)
    print("LEGO V2 DATASET VALIDATION")
    print("=" * 60)
    print(f"Source labels : {len(labels)}")
    print(f"Render groups : {len(rows)}")
    print(f"Expected views: {EXPECTED_GROUPS * VIEWS * 2}")
    print()

    expected_files = {
        DATASET / "render_summary.json"
    }

    actual_groups = {
        p.relative_to(DATASET).as_posix()
        for p in DATASET.glob("step_*/*")
        if p.is_dir()
    }

    check(
        actual_groups == set(labels),
        DATASET,
        "Actual dataset groups differ from source labels",
    )

    groups = sorted(set(labels) | set(rows))

    for index, group in enumerate(groups, start=1):

        group_path = DATASET / group
        group_before = len(ERRORS)

        for variant in ("normal", "error"):
            for view in range(VIEWS):
                path = group_path / variant / f"view_{view:04d}"

                for name in REQUIRED_FILES:
                    expected_files.add(path / name)

        print(
            f"[{index:03d}/{len(groups)}] {group}",
            end=" ",
            flush=True,
        )

        if group not in labels or group not in rows:
            check(False, group_path, "Group metadata missing")
            STATS["failed_groups"] += 1
            print("FAIL")
            continue

        row = rows[group]
        label = load_json(labels[group])

        check(
            row["status"] == "success",
            group_path,
            "Render summary status is not success",
        )

        check(
            row["views"] == VIEWS,
            group_path,
            "Unexpected number of views",
        )

        check(
            row["target_step"] == label["target_step"]
            if "target_step" in row
            else row["step"] == label["target_step"],
            group_path,
            "Source label step mismatch",
        )

        check(
            row["error_type"] == label["error_type"],
            group_path,
            "Source label error type mismatch",
        )

        check(
            group == f"step_{row['step']:03d}/{row['case']}",
            group_path,
            "Group ID mismatch",
        )

        for variant in ("normal", "error"):
            variant_path = group_path / variant

            actual_views = {
                p.name
                for p in variant_path.glob("view_*")
                if p.is_dir()
            }

            expected_views = {
                f"view_{v:04d}" for v in range(VIEWS)
            }

            check(
                actual_views == expected_views,
                variant_path,
                "Unexpected or missing view directories",
            )

        for view in range(VIEWS):

            normal_path = (
                group_path / "normal" / f"view_{view:04d}"
            )

            error_path = (
                group_path / "error" / f"view_{view:04d}"
            )

            normal = validate_view(
                normal_path,
                "normal",
                row,
                label,
                view,
            )

            error = validate_view(
                error_path,
                "error",
                row,
                label,
                view,
            )

            validate_pair(
                normal,
                error,
                group_path / f"view_{view:04d}",
                label,
            )

        if len(ERRORS) == group_before:
            STATS["passed_groups"] += 1
            print("PASS")
        else:
            STATS["failed_groups"] += 1
            print(f"FAIL ({len(ERRORS) - group_before} issues)")

    # ----------------------------------------------
    # 전체 파일 수 검사
    # ----------------------------------------------

    actual_files = {
        p for p in DATASET.rglob("*") if p.is_file()
    }

    missing_files = sorted(
        expected_files - actual_files
    )

    extra_files = sorted(
        actual_files - expected_files
    )

    check(
        not missing_files,
        DATASET,
        "Expected dataset files are missing",
    )

    check(
        STATS["checked_views"] == 4600,
        DATASET,
        "Unexpected checked view count",
    )

    check(
        STATS["checked_pairs"] == 2300,
        DATASET,
        "Unexpected checked pair count",
    )

    check(
        STATS["class_normal"] == 2300
        and STATS["class_missing"] == 740
        and STATS["class_wrong_position"] == 1000
        and STATS["class_wrong_rotation"] == 560,
        DATASET,
        "Unexpected validated image class counts",
    )

    # ----------------------------------------------
    # 검증 결과 저장
    # ----------------------------------------------

    report = {
        "status": "PASS" if not ERRORS else "FAIL",
        "statistics": dict(STATS),
        "actual_files": len(actual_files),
        "expected_files": len(expected_files),
        "missing_files": [
            str(p.relative_to(DATASET))
            for p in missing_files
        ],
        "extra_files": [
            str(p.relative_to(DATASET))
            for p in extra_files
        ],
        "errors": ERRORS,
    }

    report_path = REPORT_DIR / "validation_v2.json"

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print()
    print("=" * 60)
    print("VALIDATION RESULT")
    print("=" * 60)

    print(f"Groups passed : {STATS['passed_groups']}")
    print(f"Groups failed : {STATS['failed_groups']}")
    print(f"Views passed  : {STATS['passed_views']}")
    print(f"Views failed  : {STATS['failed_views']}")
    print(f"Pairs passed  : {STATS['passed_pairs']}")
    print(f"Pairs failed  : {STATS['failed_pairs']}")
    print(f"Total checks  : {STATS['total_checks']}")
    print(f"Passed checks : {STATS['passed_checks']}")
    print(f"Failed checks : {STATS['failed_checks']}")
    print(f"Extra files   : {len(extra_files)}")
    print(f"Missing files : {len(missing_files)}")

    if extra_files:
        print("\nExtra files:")
        for p in extra_files:
            print(p.relative_to(DATASET))

    if ERRORS:
        print("\nFirst 10 errors:")
        for item in ERRORS[:10]:
            print(item["path"])
            print("  ", item["message"])

    print(f"\nReport: {report_path}")
    print(f"Final status: {report['status']}")

    return 0 if not ERRORS else 1


if __name__ == "__main__":
    sys.exit(main())
