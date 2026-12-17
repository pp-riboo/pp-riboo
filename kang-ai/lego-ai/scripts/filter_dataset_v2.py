
import csv
import json
import sys
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image, ImageFilter


# ==================================================
# 1. 기본 설정
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "dataset" / "train_v2"
VALIDATION = ROOT / "results" / "validation" / "validation_v2.json"

OUTPUT = ROOT / "results" / "quality"
MANIFEST = ROOT / "dataset" / "manifests_v2"

VIEWS = 20

MIN_TARGET_PIXELS = 100
MIN_OBJECT_PIXELS = 2048
MIN_BBOX_SIZE = 128

EDGE_MARGIN = 2
RGB_DIFF_THRESHOLD = 12

# 지역적 RGB 차이 분석용 임시 기준
MIN_LOCAL_DIFF_RATIO = 0.01
MIN_LOCAL_MAE = 2.0


# ==================================================
# 2. 공통 함수
# ==================================================

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_image(path):
    with Image.open(path) as img:
        return np.array(img)


def relative(path):
    return path.relative_to(ROOT).as_posix()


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


def mask_iou(a, b):
    intersection = np.count_nonzero(a & b)
    union = np.count_nonzero(a | b)

    if union == 0:
        return None

    return float(intersection / union)


def quantiles(values):
    values = [
        v for v in values
        if v is not None
    ]

    if not values:
        return None

    return {
        "min": float(np.min(values)),
        "p05": float(np.percentile(values, 5)),
        "p25": float(np.percentile(values, 25)),
        "median": float(np.median(values)),
        "p75": float(np.percentile(values, 75)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
    }


# ==================================================
# 3. 개별 이미지 품질 분석
# ==================================================

def inspect_view(path):

    rgb = load_image(path / "rgb.png")
    obj = load_image(path / "object_mask.png") > 0
    target = load_image(path / "target_mask.png") > 0
    ann = load_json(path / "annotation.json")

    h, w = obj.shape

    object_pixels = int(np.count_nonzero(obj))
    target_pixels = int(np.count_nonzero(target))

    bbox = bbox_from_mask(obj)

    bbox_size = 0
    bbox_ratio = 0.0
    edge_contact = False

    if bbox is not None:

        x, y, bw, bh = bbox

        bbox_size = max(bw, bh)
        bbox_ratio = (bw * bh) / (w * h)

        edge_contact = (
            x < EDGE_MARGIN
            or y < EDGE_MARGIN
            or x + bw > w - EDGE_MARGIN
            or y + bh > h - EDGE_MARGIN
        )

    # 배경을 제외한 LEGO 객체 내부 밝기 분석
    if object_pixels > 0:

        foreground = rgb[obj].astype(np.float32)

        luminance = (
            foreground[:, 0] * 0.2126
            + foreground[:, 1] * 0.7152
            + foreground[:, 2] * 0.0722
        )

        mean_luminance = float(luminance.mean())

        dark_ratio = float(
            np.mean(luminance <= 10)
        )

        bright_ratio = float(
            np.mean(luminance >= 245)
        )

    else:

        mean_luminance = None
        dark_ratio = None
        bright_ratio = None

    return {
        "rgb": rgb,
        "object_mask": obj,
        "target_mask": target,
        "annotation": ann,

        "object_pixels": object_pixels,
        "target_pixels": target_pixels,

        "object_ratio": object_pixels / (w * h),

        "target_object_ratio": (
            target_pixels / object_pixels
            if object_pixels > 0
            else 0.0
        ),

        "bbox_size": bbox_size,
        "bbox_ratio": bbox_ratio,
        "edge_contact": edge_contact,

        "mean_luminance": mean_luminance,
        "dark_ratio": dark_ratio,
        "bright_ratio": bright_ratio,
    }


# ==================================================
# 4. 정상 / 오류 이미지 차이 분석
# ==================================================

def compare_views(normal, error):

    n_rgb = normal["rgb"].astype(np.int16)
    e_rgb = error["rgb"].astype(np.int16)

    diff = np.abs(n_rgb - e_rgb)

    # 픽셀별 RGB 채널 평균 차이
    diff_map = diff.mean(axis=2)

    object_union = (
        normal["object_mask"]
        | error["object_mask"]
    )

    target_union = (
        normal["target_mask"]
        | error["target_mask"]
    )

    # 대상 부품 주변 영역도 비교
    local_mask = np.array(
        Image.fromarray(
            target_union.astype(np.uint8) * 255
        ).filter(ImageFilter.MaxFilter(11))
    ) > 0

    global_mae = float(diff_map.mean())

    object_mae = (
        float(diff_map[object_union].mean())
        if object_union.any()
        else None
    )

    local_mae = (
        float(diff_map[local_mask].mean())
        if local_mask.any()
        else None
    )

    local_diff_ratio = (
        float(np.mean(
            diff_map[local_mask] >= RGB_DIFF_THRESHOLD
        ))
        if local_mask.any()
        else None
    )

    changed_pixels = int(np.count_nonzero(
        (diff_map >= RGB_DIFF_THRESHOLD)
        & object_union
    ))

    return {
        "identical_rgb": bool(
            np.array_equal(n_rgb, e_rgb)
        ),

        "global_mae": global_mae,
        "object_mae": object_mae,
        "local_mae": local_mae,
        "local_diff_ratio": local_diff_ratio,

        "changed_object_pixels": changed_pixels,

        "target_mask_iou": mask_iou(
            normal["target_mask"],
            error["target_mask"],
        ),

        "object_mask_iou": mask_iou(
            normal["object_mask"],
            error["object_mask"],
        ),
    }


# ==================================================
# 5. 품질 상태 분류
# ==================================================

def classify_quality(normal, error, comparison, error_type):

    reasons = []

    n_pixels = normal["target_pixels"]
    e_pixels = error["target_pixels"]

    # ----------------------------------------------
    # 정상 또는 오류 객체 자체가 비어 있는 경우
    # ----------------------------------------------

    if (
        normal["object_pixels"] == 0
        or error["object_pixels"] == 0
    ):
        return "invalid", ["empty_object"]

    # ----------------------------------------------
    # 정상 / 오류 이미지가 완전히 동일한 경우
    # ----------------------------------------------

    if comparison["identical_rgb"]:
        return "unobservable", ["identical_rgb"]

    # ----------------------------------------------
    # 오류 유형별 대상 부품 가시성
    # ----------------------------------------------

    if error_type == "missing":

        # 누락 오류는 정상 상태의 부품이 보여야 함
        if n_pixels == 0:
            return "unobservable", [
                "missing_target_hidden"
            ]

        if n_pixels < MIN_TARGET_PIXELS:
            reasons.append("small_normal_target")

    else:

        # 위치 / 방향 오류의 정상·오류 부품 가시성
        if n_pixels == 0 and e_pixels == 0:
            return "unobservable", [
                "target_hidden_in_both_views"
            ]

        if n_pixels < MIN_TARGET_PIXELS:
            reasons.append("small_normal_target")

        if e_pixels < MIN_TARGET_PIXELS:
            reasons.append("small_error_target")

    # ----------------------------------------------
    # 전체 객체 크기
    # ----------------------------------------------

    if (
        normal["object_pixels"] < MIN_OBJECT_PIXELS
        or error["object_pixels"] < MIN_OBJECT_PIXELS
    ):
        reasons.append("small_object_area")

    if (
        normal["bbox_size"] < MIN_BBOX_SIZE
        or error["bbox_size"] < MIN_BBOX_SIZE
    ):
        reasons.append("small_object_bbox")

    # ----------------------------------------------
    # 이미지 잘림 가능성
    # ----------------------------------------------

    if normal["edge_contact"] or error["edge_contact"]:
        reasons.append("possible_object_clipping")

    # ----------------------------------------------
    # 정상 / 오류의 지역적 RGB 차이
    # ----------------------------------------------

    local_mae = comparison["local_mae"]
    local_ratio = comparison["local_diff_ratio"]

    if (
        local_mae is not None
        and local_ratio is not None
        and local_mae < MIN_LOCAL_MAE
        and local_ratio < MIN_LOCAL_DIFF_RATIO
    ):
        reasons.append("weak_local_rgb_difference")

    # 노출 및 Mask IoU는 통계만 기록
    # 검은색 / 흰색 부품 및 방향 오류의 오분류 방지

    if reasons:
        return "partially_visible", reasons

    return "usable", []


# ==================================================
# 6. 이미지 쌍 검사
# ==================================================

def inspect_pair(row, view):

    group_id = row["group_id"]
    error_type = row["error_type"]

    group_path = DATASET / group_id
    view_name = f"view_{view:04d}"

    normal_path = (
        group_path / "normal" / view_name
    )

    error_path = (
        group_path / "error" / view_name
    )

    pair_id = (
        f"{group_id}/seed_{row['seed']}/{view_name}"
    )

    result = {
        "product_id": "31146",
        "submodel": "truck",
        "step": row["step"],
        "group_id": group_id,
        "pair_id": pair_id,
        "seed": row["seed"],
        "view": view,
        "error_type": error_type,

        "normal_rgb": relative(
            normal_path / "rgb.png"
        ),
        "error_rgb": relative(
            error_path / "rgb.png"
        ),

        "normal_annotation": relative(
            normal_path / "annotation.json"
        ),
        "error_annotation": relative(
            error_path / "annotation.json"
        ),
    }

    try:

        normal = inspect_view(normal_path)
        error = inspect_view(error_path)

        comparison = compare_views(normal, error)

        status, reasons = classify_quality(
            normal,
            error,
            comparison,
            error_type,
        )

        for prefix, data in (
            ("normal", normal),
            ("error", error),
        ):

            for key in (
                "object_pixels",
                "target_pixels",
                "object_ratio",
                "target_object_ratio",
                "bbox_size",
                "bbox_ratio",
                "edge_contact",
                "mean_luminance",
                "dark_ratio",
                "bright_ratio",
            ):
                result[f"{prefix}_{key}"] = data[key]

        result.update(comparison)

        result["target_instance_id"] = (
            normal["annotation"]["target_instance_id"]
        )

        result["target_part_id"] = (
            normal["annotation"]["source_error_label"]["part_id"]
        )

        result["quality_status"] = status
        result["quality_reasons"] = ";".join(reasons)

        # 초기 Baseline용 엄격한 임시 사용 기준
        result["use_for_training"] = (
            status == "usable"
        )

    except Exception as e:

        result["quality_status"] = "invalid"

        result["quality_reasons"] = (
            f"{type(e).__name__}: {e}"
        )

        result["use_for_training"] = False

    return result


# ==================================================
# 7. 전체 품질 검사
# ==================================================

def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)
    MANIFEST.mkdir(parents=True, exist_ok=True)

    # 무결성 검증 완료 여부 확인
    validation = load_json(VALIDATION)

    if validation["status"] != "PASS":
        raise RuntimeError(
            "Dataset integrity validation has not passed"
        )

    summary = load_json(
        DATASET / "render_summary.json"
    )

    if (
        len(summary) != 115
        or len({r["group_id"] for r in summary}) != 115
        or any(
            r["status"] != "success"
            or r["views"] != VIEWS
            for r in summary
        )
    ):
        raise RuntimeError(
            "Unexpected render summary"
        )

    results = []

    quality_counts = Counter()
    reason_counts = Counter()

    class_quality = {}
    group_quality = {}

    print("=" * 60)
    print("LEGO V2 DATASET QUALITY INSPECTION")
    print("=" * 60)
    print(f"Total groups : {len(summary)}")
    print(f"Total pairs  : {len(summary) * VIEWS}")
    print()

    for index, row in enumerate(summary, start=1):

        group_id = row["group_id"]
        error_type = row["error_type"]

        group_counts = Counter()

        for view in range(VIEWS):

            result = inspect_pair(row, view)

            results.append(result)

            status = result["quality_status"]

            quality_counts[status] += 1
            group_counts[status] += 1

            class_quality.setdefault(
                error_type, Counter()
            )[status] += 1

            reasons = result["quality_reasons"]

            if reasons:
                reason_counts.update(
                    reasons.split(";")
                )

        group_quality[group_id] = dict(group_counts)

        print(
            f"[{index:03d}/{len(summary)}] "
            f"{group_id} | "
            f"usable: {group_counts['usable']}/{VIEWS}",
            flush=True,
        )

    # ----------------------------------------------
    # 8. CSV Manifest 저장
    # ----------------------------------------------

    csv_path = MANIFEST / "quality_manifest_v2.csv"

    fields = list(dict.fromkeys(
        key
        for result in results
        for key in result
    ))

    with open(
        csv_path,
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(results)

    # ----------------------------------------------
    # 9. 통계 분석
    # ----------------------------------------------

    usable_pairs = quality_counts["usable"]

    metric_keys = (
        "normal_target_pixels",
        "error_target_pixels",
        "normal_object_pixels",
        "error_object_pixels",
        "normal_object_ratio",
        "error_object_ratio",
        "normal_bbox_ratio",
        "error_bbox_ratio",
        "normal_mean_luminance",
        "error_mean_luminance",
        "normal_dark_ratio",
        "error_dark_ratio",
        "normal_bright_ratio",
        "error_bright_ratio",
        "global_mae",
        "object_mae",
        "local_mae",
        "local_diff_ratio",
        "target_mask_iou",
        "object_mask_iou",
    )

    distributions = {
        key: quantiles([
            r.get(key)
            for r in results
        ])
        for key in metric_keys
    }

    class_distributions = {}

    for error_type in class_quality:

        subset = [
            r for r in results
            if r["error_type"] == error_type
        ]

        class_distributions[error_type] = {
            key: quantiles([
                r.get(key)
                for r in subset
            ])
            for key in metric_keys
        }

    # usable 데이터의 실제 클래스별 이미지 수
    training_class_counts = Counter()

    for result in results:

        if result["use_for_training"]:

            training_class_counts["normal"] += 1

            training_class_counts[
                result["error_type"]
            ] += 1

    groups_without_usable = [
        group_id
        for group_id, counts in group_quality.items()
        if counts.get("usable", 0) == 0
    ]

    report = {
        "total_groups": len(summary),
        "total_pairs": len(results),
        "total_images": len(results) * 2,

        "usable_pairs": usable_pairs,
        "usable_images": usable_pairs * 2,

        "usable_ratio": (
            usable_pairs / len(results)
            if results else 0
        ),

        "quality_counts": dict(quality_counts),

        "class_quality": {
            key: dict(value)
            for key, value in class_quality.items()
        },

        "reason_counts": dict(reason_counts),
        "group_quality": group_quality,

        "groups_without_usable": groups_without_usable,

        "training_class_counts": dict(
            training_class_counts
        ),

        "thresholds": {
            "min_target_pixels": MIN_TARGET_PIXELS,
            "min_object_pixels": MIN_OBJECT_PIXELS,
            "min_bbox_size": MIN_BBOX_SIZE,
            "edge_margin": EDGE_MARGIN,
            "rgb_diff_threshold": RGB_DIFF_THRESHOLD,
            "min_local_mae": MIN_LOCAL_MAE,
            "min_local_diff_ratio": MIN_LOCAL_DIFF_RATIO,
        },

        "distributions": distributions,
        "class_distributions": class_distributions,
    }

    report_path = OUTPUT / "quality_report_v2.json"

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            report,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # ----------------------------------------------
    # 10. 최종 결과 출력
    # ----------------------------------------------

    print()
    print("=" * 60)
    print("QUALITY INSPECTION RESULT")
    print("=" * 60)

    print(f"Total pairs       : {len(results)}")
    print(f"Total images      : {len(results) * 2}")
    print(f"Usable pairs      : {usable_pairs}")
    print(f"Usable images     : {usable_pairs * 2}")

    print(
        f"Partially visible : "
        f"{quality_counts['partially_visible']}"
    )

    print(
        f"Unobservable      : "
        f"{quality_counts['unobservable']}"
    )

    print(
        f"Invalid           : "
        f"{quality_counts['invalid']}"
    )

    print(
        f"Usable ratio      : "
        f"{report['usable_ratio'] * 100:.2f}%"
    )

    print()
    print("CLASS QUALITY")
    print("-" * 60)

    for error_type, counts in class_quality.items():
        print(error_type)

        for status, count in counts.items():
            print(f"  {status:20s}: {count}")

    print()
    print("QUALITY REASONS")
    print("-" * 60)

    for reason, count in reason_counts.most_common():
        print(f"{reason:35s}: {count}")

    print()
    print("TRAINING IMAGE COUNTS")
    print("-" * 60)

    for name in (
        "normal",
        "missing",
        "wrong_position",
        "wrong_rotation",
    ):
        print(
            f"{name:20s}: "
            f"{training_class_counts[name]}"
        )

    print()
    print(
        "Groups without usable pairs: "
        f"{len(groups_without_usable)}"
    )

    for group_id in groups_without_usable:
        print(f"  {group_id}")

    print()
    print(f"Manifest : {csv_path}")
    print(f"Report   : {report_path}")

    return 1 if quality_counts["invalid"] else 0


if __name__ == "__main__":
    sys.exit(main())
