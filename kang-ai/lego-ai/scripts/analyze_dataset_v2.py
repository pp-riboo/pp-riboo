
import csv
import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from PIL import Image


# ==================================================
# 1. 기본 설정
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

MANIFEST = (
    ROOT / "dataset" / "manifests_v2"
    / "quality_manifest_v2.csv"
)

OUTPUT = ROOT / "results" / "analysis"


# ==================================================
# 2. 공통 함수
# ==================================================

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_manifest():

    with open(
        MANIFEST, "r",
        encoding="utf-8", newline=""
    ) as f:

        return list(csv.DictReader(f))


def is_usable(row):

    return (
        row["quality_status"] == "usable"
        and row["use_for_training"].lower() == "true"
    )


# ==================================================
# 3. RGB 이미지 해시
# ==================================================

def rgb_hash(path):

    # PNG 압축 방식이 달라도 픽셀이 같으면
    # 동일 이미지로 판단한다.

    with Image.open(path) as img:

        rgb = np.asarray(
            img.convert("RGB"),
            dtype=np.uint8,
        )

    hasher = hashlib.sha256()

    hasher.update(str(rgb.shape).encode())
    hasher.update(rgb.tobytes())

    return hasher.hexdigest()


# ==================================================
# 4. 3D 조립 상태 해시
# ==================================================

def normalize_numbers(values):

    array = np.asarray(
        values, dtype=np.float64
    ).reshape(-1)

    result = []

    for value in array:

        number = round(float(value), 5)

        # -0.0과 0.0을 동일하게 처리
        result.append(
            0.0 if number == 0 else number
        )

    return tuple(result)


def state_hash(annotation):

    parts = []

    for part in annotation["parts"]:

        signature = (
            part["part_id"],
            str(part["color"]),

            normalize_numbers(
                part["ldraw_position"]
            ),

            normalize_numbers(
                part["ldraw_matrix"]
            ),
        )

        parts.append(signature)

    # 부품 순서 및 Instance ID와 무관하게
    # 동일한 부품 배치를 찾는다.
    parts.sort()

    state = {
        "product_id": annotation["product_id"],
        "submodel": annotation["submodel"],
        "parts": parts,
    }

    encoded = json.dumps(
        state,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


# ==================================================
# 5. 중복 데이터 분석
# ==================================================

def summarize_duplicates(index):

    duplicates = []
    cross_group = []
    cross_class = []

    for signature, entries in index.items():

        if len(entries) < 2:
            continue

        groups = sorted({
            e["group_id"] for e in entries
        })

        classes = sorted({
            e["class"] for e in entries
        })

        steps = sorted({
            e["step"] for e in entries
        })

        record = {
            "hash": signature,
            "count": len(entries),
            "groups": groups,
            "classes": classes,
            "steps": steps,
            "entries": entries,
        }

        duplicates.append(record)

        if len(groups) > 1:
            cross_group.append(record)

        if len(classes) > 1:
            cross_class.append(record)

    return {
        "duplicate_sets": duplicates,
        "cross_group_sets": cross_group,
        "cross_class_sets": cross_class,
    }


# ==================================================
# 6. 전체 데이터셋 분석
# ==================================================

def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    rows = load_manifest()

    if len(rows) != 2300:

        raise RuntimeError(
            f"Expected 2300 pairs, got {len(rows)}"
        )

    if len({
        r["pair_id"] for r in rows
    }) != len(rows):

        raise RuntimeError(
            "Duplicate pair IDs in manifest"
        )

    usable_rows = [
        row for row in rows
        if is_usable(row)
    ]

    quality_counts = Counter()
    class_counts = Counter()
    step_counts = Counter()

    group_stats = defaultdict(Counter)
    group_reasons = defaultdict(Counter)

    rgb_index = defaultdict(list)
    state_index = defaultdict(list)

    # 동일 그룹 및 variant에서 상태가
    # 촬영 각도에 따라 변하는지 검사
    group_state_hashes = defaultdict(set)

    print("=" * 60)
    print("LEGO V2 DATASET ANALYSIS")
    print("=" * 60)

    print(f"Total pairs  : {len(rows)}")
    print(f"Usable pairs : {len(usable_rows)}")
    print()

    # ----------------------------------------------
    # 7. 품질 및 그룹별 데이터 통계
    # ----------------------------------------------

    for row in rows:

        group = row["group_id"]
        quality = row["quality_status"]

        quality_counts[quality] += 1

        group_stats[group][quality] += 1

        reasons = row["quality_reasons"]

        if reasons:

            group_reasons[group].update(
                reasons.split(";")
            )

    # ----------------------------------------------
    # 8. 학습 후보 이미지 및 3D 상태 검사
    # ----------------------------------------------

    for index, row in enumerate(
        usable_rows, start=1
    ):

        group = row["group_id"]
        step = int(row["step"])

        step_counts[step] += 2

        for variant in ("normal", "error"):

            image_path = ROOT / row[f"{variant}_rgb"]

            annotation_path = (
                ROOT / row[f"{variant}_annotation"]
            )

            annotation = load_json(annotation_path)

            class_name = (
                "normal"
                if variant == "normal"
                else row["error_type"]
            )

            class_counts[class_name] += 1

            if annotation["error_type"] != class_name:

                raise RuntimeError(
                    f"Class mismatch: {annotation_path}"
                )

            entry = {
                "group_id": group,
                "pair_id": row["pair_id"],
                "step": step,
                "variant": variant,
                "class": class_name,
                "image_path": row[f"{variant}_rgb"],
                "annotation_path": (
                    row[f"{variant}_annotation"]
                ),
            }

            image_signature = rgb_hash(image_path)

            rgb_index[image_signature].append(entry)

            model_signature = state_hash(annotation)

            state_index[model_signature].append(entry)

            group_state_hashes[
                (group, variant)
            ].add(model_signature)

        if index % 100 == 0:

            print(
                f"Analyzed {index}/{len(usable_rows)} pairs",
                flush=True,
            )

    # ----------------------------------------------
    # 9. 정확히 동일한 RGB 분석
    # ----------------------------------------------

    rgb_duplicates = summarize_duplicates(
        rgb_index
    )

    # ----------------------------------------------
    # 10. 동일한 3D 상태 분석
    # ----------------------------------------------

    state_duplicates = summarize_duplicates(
        state_index
    )

    # 같은 정상 단계가 여러 오류 그룹에
    # 존재하는 것은 현재 데이터 구조상 정상이다.

    shared_normal_states = []

    shared_error_states = []

    for signature, entries in state_index.items():

        normal_groups = sorted({
            e["group_id"]
            for e in entries
            if e["variant"] == "normal"
        })

        error_groups = sorted({
            e["group_id"]
            for e in entries
            if e["variant"] == "error"
        })

        if len(normal_groups) > 1:

            shared_normal_states.append({
                "hash": signature,
                "groups": normal_groups,
            })

        if len(error_groups) > 1:

            shared_error_states.append({
                "hash": signature,
                "groups": error_groups,

                "classes": sorted({
                    e["class"]
                    for e in entries
                    if e["variant"] == "error"
                }),
            })

    # ----------------------------------------------
    # 11. 그룹 내부 3D 상태 일관성
    # ----------------------------------------------

    inconsistent_groups = []

    for key, signatures in group_state_hashes.items():

        group, variant = key

        if len(signatures) > 1:

            inconsistent_groups.append({
                "group_id": group,
                "variant": variant,
                "state_count": len(signatures),
            })

    # ----------------------------------------------
    # 12. 학습 불가능 및 부족 그룹
    # ----------------------------------------------

    excluded_groups = []
    low_usable_groups = []

    for group, counts in group_stats.items():

        usable = counts["usable"]

        record = {
            "group_id": group,
            "usable_pairs": usable,
            "quality_counts": dict(counts),
            "reasons": dict(group_reasons[group]),
        }

        if usable == 0:

            excluded_groups.append(record)

        elif usable < 5:

            low_usable_groups.append(record)

    # ----------------------------------------------
    # 13. 고유 3D 상태 개수
    # ----------------------------------------------

    normal_states = set()
    error_states = set()

    for signature, entries in state_index.items():

        if any(
            e["variant"] == "normal"
            for e in entries
        ):

            normal_states.add(signature)

        if any(
            e["variant"] == "error"
            for e in entries
        ):

            error_states.add(signature)

    # ----------------------------------------------
    # 14. 결과 저장
    # ----------------------------------------------

    report = {

        "total_pairs": len(rows),

        "usable_pairs": len(usable_rows),

        "usable_images": len(usable_rows) * 2,

        "quality_counts": dict(quality_counts),

        "class_counts": dict(class_counts),

        "step_image_counts": dict(
            sorted(step_counts.items())
        ),

        "total_groups": len(group_stats),

        "usable_groups": (
            len(group_stats) - len(excluded_groups)
        ),

        "excluded_groups": excluded_groups,

        "low_usable_groups": low_usable_groups,

        "unique_rgb_images": len(rgb_index),

        "unique_normal_states": len(normal_states),

        "unique_error_states": len(error_states),

        "unique_total_states": len(state_index),

        "rgb_duplicates": rgb_duplicates,

        "shared_normal_states": shared_normal_states,

        "shared_error_states": shared_error_states,

        "cross_class_states": (
            state_duplicates["cross_class_sets"]
        ),

        "normal_error_state_overlap": sorted(
            normal_states & error_states
        ),

        "inconsistent_groups": inconsistent_groups,
    }

    report_path = OUTPUT / "analysis_v2.json"

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            report, f,
            indent=2,
            ensure_ascii=False,
        )

    # ----------------------------------------------
    # 15. 최종 출력
    # ----------------------------------------------

    print()
    print("=" * 60)
    print("DATASET ANALYSIS RESULT")
    print("=" * 60)

    print(f"Usable pairs          : {len(usable_rows)}")
    print(f"Usable images         : {len(usable_rows) * 2}")
    print(f"Usable groups         : {report['usable_groups']}")
    print(f"Excluded groups       : {len(excluded_groups)}")
    print(f"Low usable groups     : {len(low_usable_groups)}")

    print()
    print("UNIQUE DATA")
    print("-" * 60)

    print(f"Unique RGB images     : {len(rgb_index)}")
    print(f"Unique normal states  : {len(normal_states)}")
    print(f"Unique error states   : {len(error_states)}")
    print(f"Unique total states   : {len(state_index)}")

    print()
    print("DUPLICATE / LEAKAGE ANALYSIS")
    print("-" * 60)

    print(
        "Exact RGB duplicate sets :",
        len(rgb_duplicates["duplicate_sets"])
    )

    print(
        "Cross-group RGB sets     :",
        len(rgb_duplicates["cross_group_sets"])
    )

    print(
        "Cross-class RGB sets     :",
        len(rgb_duplicates["cross_class_sets"])
    )

    print(
        "Shared normal states     :",
        len(shared_normal_states)
    )

    print(
        "Shared error states      :",
        len(shared_error_states)
    )

    print(
        "Cross-class 3D states    :",
        len(state_duplicates["cross_class_sets"])
    )

    print(
        "Normal-error overlap     :",
        len(normal_states & error_states)
    )

    print(
        "Inconsistent groups      :",
        len(inconsistent_groups)
    )

    print()
    print("CLASS DISTRIBUTION")
    print("-" * 60)

    for name, count in class_counts.items():

        print(f"{name:20s}: {count}")

    print()
    print("STEP DISTRIBUTION")
    print("-" * 60)

    for step, count in sorted(step_counts.items()):

        print(f"Step {step:03d}: {count} images")

    print()
    print("EXCLUDED GROUPS")
    print("-" * 60)

    for record in excluded_groups:

        print(record["group_id"])
        print("  Reasons:", record["reasons"])

    print()
    print("LOW USABLE GROUPS")
    print("-" * 60)

    for record in low_usable_groups:

        print(
            record["group_id"],
            f"{record['usable_pairs']}/20"
        )

    print()
    print("SHARED ERROR STATES")
    print("-" * 60)

    for record in shared_error_states:

        print("  Groups:", record["groups"])
        print("  Classes:", record["classes"])

    print()
    print("CROSS-CLASS 3D STATES")
    print("-" * 60)

    for record in state_duplicates["cross_class_sets"]:

        print("  Groups:", record["groups"])
        print("  Classes:", record["classes"])
        print("  Steps:", record["steps"])

    print()
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
