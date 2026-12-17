
import csv
import json
import random
import math

from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations

from analyze_dataset_v2 import rgb_hash, state_hash


# ==================================================
# 1. 기본 설정
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

MANIFEST_DIR = ROOT / "dataset" / "manifests_v2"

QUALITY_MANIFEST = (
    MANIFEST_DIR / "quality_manifest_v2.csv"
)

ANALYSIS_REPORT = (
    ROOT / "results" / "analysis" / "analysis_v2.json"
)

OUTPUT = ROOT / "results" / "split"

SEED = 42
NUM_TRIALS = 5000

SPLITS = ("train", "val", "test")

RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}

CLASSES = (
    "normal",
    "missing",
    "wrong_position",
    "wrong_rotation",
)

ERROR_CLASSES = CLASSES[1:]

CLASS_TO_IDX = {
    name: index
    for index, name in enumerate(CLASSES)
}


# ==================================================
# 2. 공통 함수
# ==================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def load_json(path):

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_csv(path):

    with open(
        path, "r",
        encoding="utf-8", newline=""
    ) as f:

        return list(csv.DictReader(f))


def save_csv(path, rows):

    if not rows:
        raise RuntimeError(f"Empty CSV: {path}")

    fields = list(dict.fromkeys(
        key
        for row in rows
        for key in row
    ))

    with open(
        path, "w",
        encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(rows)


def save_json(path, data):

    with open(path, "w", encoding="utf-8") as f:

        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
        )


# ==================================================
# 3. 사전 분석 결과 검사
# ==================================================

def validate_analysis(rows):

    report = load_json(ANALYSIS_REPORT)

    require(
        len(rows) == report["usable_pairs"] == 2012,
        "Usable pair count mismatch",
    )

    require(
        report["usable_images"] == 4024,
        "Unexpected usable image count",
    )

    require(
        report["usable_groups"] == 114,
        "Unexpected usable group count",
    )

    require(
        not report["rgb_duplicates"]["duplicate_sets"],
        "Duplicate RGB images exist",
    )

    require(
        not report["shared_error_states"],
        "Shared error states exist",
    )

    require(
        not report["cross_class_states"],
        "Cross-class 3D states exist",
    )

    require(
        not report["normal_error_state_overlap"],
        "Normal-error state overlap exists",
    )

    require(
        not report["inconsistent_groups"],
        "Inconsistent group states exist",
    )


# ==================================================
# 4. Group 단위 데이터 구성
# ==================================================

def build_groups(rows):

    groups = {}

    for row in rows:

        group_id = row["group_id"]
        error_type = row["error_type"]
        step = int(row["step"])

        require(
            error_type in ERROR_CLASSES,
            f"Unknown error type: {error_type}",
        )

        if group_id not in groups:

            groups[group_id] = {
                "group_id": group_id,
                "error_type": error_type,
                "step": step,
                "rows": [],
            }

        group = groups[group_id]

        require(
            group["error_type"] == error_type,
            f"Mixed error types: {group_id}",
        )

        require(
            group["step"] == step,
            f"Mixed steps: {group_id}",
        )

        group["rows"].append(row)

    for group in groups.values():

        group["pair_count"] = len(group["rows"])

    require(
        len(groups) == 114,
        "Unexpected group count",
    )

    return groups


# ==================================================
# 5. 클래스별 Group 분할 수 계산
# ==================================================

def get_group_quotas(groups):

    by_class = defaultdict(list)

    for group_id, group in groups.items():

        by_class[group["error_type"]].append(
            group_id
        )

    quotas = {}

    for error_type in ERROR_CLASSES:

        by_class[error_type].sort()

        count = len(by_class[error_type])

        n_val = max(
            1, round(count * RATIOS["val"])
        )

        n_test = max(
            1, round(count * RATIOS["test"])
        )

        n_train = count - n_val - n_test

        require(
            n_train > 0,
            f"Insufficient groups: {error_type}",
        )

        quotas[error_type] = {
            "train": n_train,
            "val": n_val,
            "test": n_test,
        }

    return by_class, quotas


# ==================================================
# 6. 분할 후보 생성
# ==================================================

def generate_candidate(
    by_class,
    quotas,
    rng,
):

    assignment = {}

    for error_type in ERROR_CLASSES:

        ids = list(by_class[error_type])

        rng.shuffle(ids)

        n_train = quotas[error_type]["train"]
        n_val = quotas[error_type]["val"]

        train_ids = ids[:n_train]

        val_ids = ids[
            n_train:n_train + n_val
        ]

        test_ids = ids[
            n_train + n_val:
        ]

        for split, selected in (
            ("train", train_ids),
            ("val", val_ids),
            ("test", test_ids),
        ):

            for group_id in selected:

                assignment[group_id] = split

    return assignment


# ==================================================
# 7. 분할 품질 평가
# ==================================================

def calculate_split_score(
    assignment,
    groups,
    total_class_pairs,
    all_steps,
):

    split_class_pairs = {
        split: Counter()
        for split in SPLITS
    }

    split_steps = {
        split: set()
        for split in SPLITS
    }

    split_totals = Counter()

    for group_id, split in assignment.items():

        group = groups[group_id]

        count = group["pair_count"]
        error_type = group["error_type"]

        split_totals[split] += count

        split_class_pairs[split][error_type] += count

        split_steps[split].add(
            group["step"]
        )

    # 현재 16개 정상 단계가 모두 학습에 포함되어야 함
    if split_steps["train"] != all_steps:

        return math.inf

    score = 0.0

    total_pairs = sum(
        total_class_pairs.values()
    )

    # 전체 이미지 수 비율 오차
    for split in SPLITS:

        actual_ratio = (
            split_totals[split] / total_pairs
        )

        score += 2.0 * (
            actual_ratio - RATIOS[split]
        ) ** 2

    # 오류 유형별 비율 오차
    for error_type in ERROR_CLASSES:

        total = total_class_pairs[error_type]

        for split in SPLITS:

            actual_ratio = (
                split_class_pairs[split][error_type]
                / total
            )

            score += (
                actual_ratio - RATIOS[split]
            ) ** 2

    return score


# ==================================================
# 8. 최적 분할 후보 탐색
# ==================================================

def find_best_split(groups):

    by_class, quotas = get_group_quotas(groups)

    rng = random.Random(SEED)

    total_class_pairs = Counter()

    for group in groups.values():

        total_class_pairs[
            group["error_type"]
        ] += group["pair_count"]

    all_steps = {
        group["step"]
        for group in groups.values()
    }

    best_score = math.inf
    best_assignment = None

    valid_trials = 0

    print("=" * 60)
    print("SEARCHING OPTIMAL DATASET SPLIT")
    print("=" * 60)

    print(f"Random seed : {SEED}")
    print(f"Trials      : {NUM_TRIALS}")
    print(f"Groups      : {len(groups)}")
    print(f"Steps       : {len(all_steps)}")
    print()

    for trial in range(NUM_TRIALS):

        assignment = generate_candidate(
            by_class,
            quotas,
            rng,
        )

        score = calculate_split_score(
            assignment,
            groups,
            total_class_pairs,
            all_steps,
        )

        if math.isfinite(score):

            valid_trials += 1

            if score < best_score:

                best_score = score
                best_assignment = assignment.copy()

        if (trial + 1) % 1000 == 0:

            print(
                f"Trial {trial + 1}/{NUM_TRIALS} "
                f"| best score: {best_score:.8f}",
                flush=True,
            )

    require(
        best_assignment is not None,
        "No valid split found",
    )

    print(f"\nValid candidates: {valid_trials}")

    return (
        best_assignment,
        best_score,
        quotas,
        valid_trials,
    )


# ==================================================
# 9. Pair / Image Manifest 생성
# ==================================================

def build_manifests(groups, assignment):

    pair_rows = []
    image_rows = []

    for group_id in sorted(groups):

        group = groups[group_id]

        split = assignment[group_id]

        rows = sorted(
            group["rows"],
            key=lambda r: r["pair_id"],
        )

        for row in rows:

            pair_record = dict(row)

            pair_record["split"] = split

            pair_rows.append(pair_record)

            for variant in ("normal", "error"):

                class_name = (
                    "normal"
                    if variant == "normal"
                    else row["error_type"]
                )

                rgb_path = Path(
                    row[f"{variant}_rgb"]
                )

                view_path = rgb_path.parent

                record = {
                    "product_id": row["product_id"],
                    "submodel": row["submodel"],
                    "step": int(row["step"]),
                    "group_id": group_id,
                    "pair_id": row["pair_id"],
                    "variant": variant,
                    "split": split,

                    "class_name": class_name,
                    "class_idx": CLASS_TO_IDX[class_name],

                    "reference_error": row["error_type"],

                    "rgb_path": rgb_path.as_posix(),

                    "annotation_path": (
                        row[f"{variant}_annotation"]
                    ),

                    "instance_mask_path": (
                        view_path / "instance_mask.png"
                    ).as_posix(),

                    "object_mask_path": (
                        view_path / "object_mask.png"
                    ).as_posix(),

                    "target_mask_path": (
                        view_path / "target_mask.png"
                    ).as_posix(),

                    "quality_status": row["quality_status"],
                }

                image_rows.append(record)

    return pair_rows, image_rows


# ==================================================
# 10. 데이터 누수 최종 검사
# ==================================================

def validate_split(
    groups,
    pair_rows,
    image_rows,
):

    print()
    print("=" * 60)
    print("DATA LEAKAGE VALIDATION")
    print("=" * 60)

    require(
        len(pair_rows) == 2012,
        "Incorrect pair count",
    )

    require(
        len(image_rows) == 4024,
        "Incorrect image count",
    )

    require(
        len({
            row["pair_id"]
            for row in pair_rows
        }) == len(pair_rows),
        "Duplicate pair IDs",
    )

    require(
        len({
            row["rgb_path"]
            for row in image_rows
        }) == len(image_rows),
        "Duplicate image paths",
    )

    split_groups = {
        split: set()
        for split in SPLITS
    }

    split_pairs = {
        split: set()
        for split in SPLITS
    }

    split_rgb_hashes = {
        split: set()
        for split in SPLITS
    }

    split_error_states = {
        split: set()
        for split in SPLITS
    }

    split_normal_states = {
        split: set()
        for split in SPLITS
    }

    pair_members = defaultdict(list)

    # 실제 파일을 다시 읽고 해시 재계산
    for index, row in enumerate(
        image_rows, start=1
    ):

        split = row["split"]

        split_groups[split].add(
            row["group_id"]
        )

        split_pairs[split].add(
            row["pair_id"]
        )

        pair_members[row["pair_id"]].append(row)

        image_path = ROOT / row["rgb_path"]

        annotation = load_json(
            ROOT / row["annotation_path"]
        )

        require(
            annotation["pair_id"] == row["pair_id"],
            f"Annotation pair mismatch: {image_path}",
        )

        require(
            annotation["variant"] == row["variant"],
            f"Variant mismatch: {image_path}",
        )

        require(
            annotation["error_type"] == row["class_name"],
            f"Class mismatch: {image_path}",
        )

        image_signature = rgb_hash(image_path)

        split_rgb_hashes[split].add(
            image_signature
        )

        model_signature = state_hash(annotation)

        if row["variant"] == "normal":

            split_normal_states[split].add(
                model_signature
            )

        else:

            split_error_states[split].add(
                model_signature
            )

        if index % 500 == 0:

            print(
                f"Validated {index}/{len(image_rows)} images",
                flush=True,
            )

    # 정상 / 오류 이미지 쌍 확인
    for pair_id, members in pair_members.items():

        require(
            len(members) == 2,
            f"Invalid pair size: {pair_id}",
        )

        require(
            {m["variant"] for m in members}
            == {"normal", "error"},
            f"Invalid pair variants: {pair_id}",
        )

        require(
            len({m["split"] for m in members}) == 1,
            f"Pair leakage: {pair_id}",
        )

        require(
            len({m["group_id"] for m in members}) == 1,
            f"Pair group mismatch: {pair_id}",
        )

    # 그룹 / 이미지 / 오류 3D 상태 중복 검사
    normal_overlap = {}

    for a, b in combinations(SPLITS, 2):

        require(
            not split_groups[a] & split_groups[b],
            f"Group leakage: {a} / {b}",
        )

        require(
            not split_pairs[a] & split_pairs[b],
            f"Pair leakage: {a} / {b}",
        )

        require(
            not split_rgb_hashes[a] & split_rgb_hashes[b],
            f"RGB leakage: {a} / {b}",
        )

        require(
            not split_error_states[a] & split_error_states[b],
            f"Error state leakage: {a} / {b}",
        )

        overlap = (
            split_normal_states[a]
            & split_normal_states[b]
        )

        normal_overlap[f"{a}_{b}"] = len(overlap)

    all_normal = set().union(
        *split_normal_states.values()
    )

    all_errors = set().union(
        *split_error_states.values()
    )

    all_rgb = set().union(
        *split_rgb_hashes.values()
    )

    require(
        len(all_rgb) == len(image_rows),
        "Duplicate RGB images detected",
    )

    require(
        not all_normal & all_errors,
        "Normal-error 3D state conflict",
    )

    require(
        len(all_normal) == 16,
        "Unexpected normal state count",
    )

    require(
        len(all_errors) == 114,
        "Unexpected error state count",
    )

    require(
        len(split_normal_states["train"]) == 16,
        "Training does not contain all normal states",
    )

    require(
        set().union(*split_groups.values())
        == set(groups),
        "Missing groups",
    )

    print()
    print("Group leakage       : 0")
    print("Pair leakage        : 0")
    print("RGB leakage         : 0")
    print("Error state leakage : 0")
    print("Normal-error overlap: 0")

    print("\nShared normal states (allowed):")

    for key, count in normal_overlap.items():

        print(f"  {key}: {count}")

    print("\nSplit validation: PASS")

    return {
        "status": "PASS",
        "group_leakage": 0,
        "pair_leakage": 0,
        "rgb_leakage": 0,
        "error_state_leakage": 0,
        "normal_error_overlap": 0,
        "shared_normal_states": normal_overlap,
    }


# ==================================================
# 11. Split별 통계 생성
# ==================================================

def summarize_split(image_rows):

    statistics = {}

    for split in SPLITS:

        rows = [
            row for row in image_rows
            if row["split"] == split
        ]

        class_counts = Counter(
            row["class_name"]
            for row in rows
        )

        require(
            all(class_counts[c] > 0 for c in CLASSES),
            f"Missing class in {split}",
        )

        statistics[split] = {
            "images": len(rows),

            "pairs": len({
                row["pair_id"]
                for row in rows
            }),

            "groups": len({
                row["group_id"]
                for row in rows
            }),

            "steps": sorted({
                row["step"]
                for row in rows
            }),

            "ratio": len(rows) / len(image_rows),

            "class_counts": {
                name: class_counts[name]
                for name in CLASSES
            },
        }

    return statistics


# ==================================================
# 12. Weighted Cross Entropy 가중치 계산
# ==================================================

def calculate_class_weights(statistics):

    train = statistics["train"]

    total = train["images"]

    num_classes = len(CLASSES)

    weights = {}

    for name in CLASSES:

        count = train["class_counts"][name]

        weights[name] = (
            total / (num_classes * count)
        )

    return weights


# ==================================================
# 13. 메인 함수
# ==================================================

def main():

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = load_csv(QUALITY_MANIFEST)

    usable_rows = [
        row for row in rows
        if row["quality_status"] == "usable"
        and row["use_for_training"].lower() == "true"
    ]

    validate_analysis(usable_rows)

    groups = build_groups(usable_rows)

    (
        assignment,
        score,
        quotas,
        valid_trials,
    ) = find_best_split(groups)

    pair_rows, image_rows = build_manifests(
        groups,
        assignment,
    )

    # 검증을 통과한 경우에만 Manifest 저장
    leakage_report = validate_split(
        groups,
        pair_rows,
        image_rows,
    )

    statistics = summarize_split(
        image_rows
    )

    class_weights = calculate_class_weights(
        statistics
    )

    # ----------------------------------------------
    # 전체 Manifest
    # ----------------------------------------------

    save_csv(
        MANIFEST_DIR / "pairs_v2.csv",
        pair_rows,
    )

    save_csv(
        MANIFEST_DIR / "images_v2.csv",
        image_rows,
    )

    # ----------------------------------------------
    # Split별 Manifest
    # ----------------------------------------------

    for split in SPLITS:

        selected_pairs = [
            row for row in pair_rows
            if row["split"] == split
        ]

        selected_images = [
            row for row in image_rows
            if row["split"] == split
        ]

        save_csv(
            MANIFEST_DIR / f"{split}_pairs.csv",
            selected_pairs,
        )

        save_csv(
            MANIFEST_DIR / f"{split}_images.csv",
            selected_images,
        )

    # ----------------------------------------------
    # Group 분할 결과
    # ----------------------------------------------

    save_json(
        MANIFEST_DIR / "group_split_v2.json",
        assignment,
    )

    # ----------------------------------------------
    # 클래스 인덱스
    # ----------------------------------------------

    save_json(
        MANIFEST_DIR / "class_to_idx.json",
        CLASS_TO_IDX,
    )

    # ----------------------------------------------
    # 클래스 가중치
    # ----------------------------------------------

    save_json(
        MANIFEST_DIR / "class_weights.json",
        class_weights,
    )

    # ----------------------------------------------
    # 전체 결과 저장
    # ----------------------------------------------

    report = {
        "seed": SEED,
        "trials": NUM_TRIALS,
        "valid_trials": valid_trials,
        "split_score": score,

        "evaluation_scope": (
            "Known product and assembly steps, "
            "unseen error states"
        ),

        "target_ratios": RATIOS,
        "group_quotas": quotas,
        "statistics": statistics,
        "class_to_idx": CLASS_TO_IDX,
        "class_weights": class_weights,
        "leakage_validation": leakage_report,
    }

    report_path = OUTPUT / "split_report_v2.json"

    save_json(report_path, report)

    # ----------------------------------------------
    # 최종 결과 출력
    # ----------------------------------------------

    print()
    print("=" * 60)
    print("DATASET SPLIT RESULT")
    print("=" * 60)

    for split in SPLITS:

        stat = statistics[split]

        print()
        print(split.upper())
        print("-" * 60)

        print(f"Groups : {stat['groups']}")
        print(f"Pairs  : {stat['pairs']}")
        print(f"Images : {stat['images']}")
        print(f"Ratio  : {stat['ratio'] * 100:.2f}%")
        print(f"Steps  : {len(stat['steps'])}")

        print("Classes:")

        for name, count in stat["class_counts"].items():

            print(f"  {name:20s}: {count}")

    print()
    print("CLASS WEIGHTS (TRAIN ONLY)")
    print("-" * 60)

    for name in CLASSES:

        print(
            f"{name:20s}: "
            f"{class_weights[name]:.6f}"
        )

    print()
    print("CLASS TO INDEX")
    print("-" * 60)

    for name, idx in CLASS_TO_IDX.items():

        print(f"{name:20s}: {idx}")

    print()
    print(f"Total images : {len(image_rows)}")
    print(f"Total pairs  : {len(pair_rows)}")
    print(f"Total groups : {len(groups)}")

    print(f"\nManifest directory: {MANIFEST_DIR}")
    print(f"Report: {report_path}")
    print("Final status: PASS")


if __name__ == "__main__":
    main()
