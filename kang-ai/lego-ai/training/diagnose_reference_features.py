
import json
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image

from reference_dataset import ReferenceDataset, ROOT
from train_resnet18 import get_device


GRID = 32
PATCH = 16
PATCH_COUNT = 1024
TOP_K = 32


def load_mask(relative_path):

    with Image.open(ROOT / relative_path) as image:
        mask = np.asarray(image)

    if mask.ndim == 3:
        mask = np.any(mask[..., :3] != 0, axis=-1)
    else:
        mask = mask != 0

    assert mask.shape == (512, 512)

    return mask


def mask_to_patch(mask):

    return mask.reshape(
        GRID, PATCH, GRID, PATCH
    ).any(axis=(1, 3)).reshape(-1)


def build_local_mask(device):

    indices = torch.arange(
        PATCH_COUNT,
        device=device,
    )

    y = indices // GRID
    x = indices % GRID

    return (
        ((y[:, None] - y[None, :]).abs() <= 2)
        &
        ((x[:, None] - x[None, :]).abs() <= 2)
    )


def calculate_maps(query, reference, local_mask):

    query = F.normalize(
        query.float(), dim=-1
    )

    reference = F.normalize(
        reference.float(), dim=-1
    )

    # 동일 좌표의 Cosine Distance
    direct = (
        1 - (query * reference).sum(dim=-1)
    ).clamp(0, 2)

    # 주변 5 x 5 Patch Matching
    similarity = torch.bmm(
        query,
        reference.transpose(1, 2),
    )

    similarity.masked_fill_(
        ~local_mask,
        float("-inf"),
    )

    # Query -> Reference
    local_query = (
        1 - similarity.max(dim=2).values
    ).clamp(0, 2)

    # Reference -> Query
    local_reference = (
        1 - similarity.max(dim=1).values
    ).clamp(0, 2)

    return torch.stack(
        [direct, local_query, local_reference],
        dim=1,
    )


def topk_score(values):

    return float(
        np.partition(values, -TOP_K)[-TOP_K:].mean()
    )


def localization_auc(
    values,
    target_mask,
    foreground_mask,
):

    positive = values[target_mask]

    negative = values[
        foreground_mask & ~target_mask
    ]

    if len(positive) == 0 or len(negative) == 0:
        return None

    # 실제 오류 Patch가 정상 Patch보다
    # 높은 점수를 받는 확률
    greater = (
        positive[:, None] > negative[None, :]
    ).mean()

    equal = (
        positive[:, None] == negative[None, :]
    ).mean()

    return float(greater + 0.5 * equal)


def pair_win(normal_score, error_score):

    if error_score > normal_score:
        return 1.0

    if error_score == normal_score:
        return 0.5

    return 0.0


def mean_valid(values):

    valid = [
        x for x in values if x is not None
    ]

    if not valid:
        return None

    return float(np.mean(valid))


def summarize(records):

    result = {
        "pairs": len(records),
    }

    for method in [
        "direct",
        "local_query",
        "local_reference",
    ]:

        scores = [
            r[method] for r in records
        ]

        result[method] = {
            "pair_win_rate": mean_valid([
                s["pair_win"] for s in scores
            ]),

            "normal_reference_score": mean_valid([
                s["normal_score"] for s in scores
            ]),

            "error_reference_score": mean_valid([
                s["error_score"] for s in scores
            ]),

            "same_view_error_score": mean_valid([
                s["oracle_score"] for s in scores
            ]),

            "different_view_localization_auc":
                mean_valid([
                    s["different_view_auc"]
                    for s in scores
                ]),

            "same_view_localization_auc":
                mean_valid([
                    s["same_view_auc"]
                    for s in scores
                ]),

            "valid_localization_pairs": sum(
                s["same_view_auc"] is not None
                for s in scores
            ),
        }

    return result


def main():

    device = get_device()

    # Test 데이터는 사용하지 않음
    dataset = ReferenceDataset("val")

    local_mask = build_local_mask(device)

    pairs = defaultdict(list)

    for i, row in enumerate(dataset.rows):
        pairs[row["pair_id"]].append(i)

    assert len(pairs) == 300

    records = []

    with torch.inference_mode():

        for count, (pair_id, indices) in enumerate(
            pairs.items(), start=1
        ):

            assert len(indices) == 2

            normal_index = next(
                i for i in indices
                if dataset.labels[i] == 0
            )

            error_index = next(
                i for i in indices
                if dataset.labels[i] != 0
            )

            normal_row = dataset.get_metadata(
                normal_index
            )

            error_row = dataset.get_metadata(
                error_index
            )

            normal_pair, _ = dataset[normal_index]
            error_pair, _ = dataset[error_index]

            normal = normal_pair[0]
            error = error_pair[0]
            reference = normal_pair[1]

            # 두 검사 이미지의 Reference가 동일
            assert torch.equal(
                reference,
                error_pair[1],
            )

            # 실험 A, B, C
            query_batch = torch.stack([
                normal,
                error,
                error,
            ]).to(device)

            reference_batch = torch.stack([
                reference,
                reference,
                normal,
            ]).to(device)

            maps = calculate_maps(
                query_batch,
                reference_batch,
                local_mask,
            ).cpu().numpy()

            assert np.isfinite(maps).all()

            # --------------------------------------
            # 실제 오류 영역 정답 생성
            # Mask는 평가에만 사용
            # --------------------------------------

            normal_target = load_mask(
                normal_row["target_mask_path"]
            )

            error_target = load_mask(
                error_row["target_mask_path"]
            )

            # 누락, 위치, 방향 오류 영역
            target = mask_to_patch(
                normal_target | error_target
            )

            foreground = mask_to_patch(
                load_mask(
                    normal_row["object_mask_path"]
                )
                |
                load_mask(
                    error_row["object_mask_path"]
                )
            )

            record = {
                "pair_id": pair_id,
                "class_name": error_row["class_name"],
                "angle": float(
                    error_row["reference_angle_deg"]
                ),
            }

            for j, method in enumerate([
                "direct",
                "local_query",
                "local_reference",
            ]):

                normal_map = maps[0, j]
                error_map = maps[1, j]
                oracle_map = maps[2, j]

                normal_score = topk_score(normal_map)
                error_score = topk_score(error_map)

                # 역방향 Matching은 Reference 좌표
                # 기준이므로 다른 각도에서는
                # Query Mask와 직접 비교하지 않음
                different_view_auc = None

                if method != "local_reference":

                    different_view_auc = (
                        localization_auc(
                            error_map,
                            target,
                            foreground,
                        )
                    )

                record[method] = {
                    "normal_score": normal_score,
                    "error_score": error_score,

                    "oracle_score":
                        topk_score(oracle_map),

                    "pair_win": pair_win(
                        normal_score,
                        error_score,
                    ),

                    "different_view_auc":
                        different_view_auc,

                    "same_view_auc":
                        localization_auc(
                            oracle_map,
                            target,
                            foreground,
                        ),
                }

            records.append(record)

            if count % 50 == 0:
                print(f"Processed {count}/300")

    # ----------------------------------------------
    # 결과 집계
    # ----------------------------------------------

    report = {
        "overall": summarize(records),

        "by_error_type": {
            name: summarize([
                r for r in records
                if r["class_name"] == name
            ])
            for name in [
                "missing",
                "wrong_position",
                "wrong_rotation",
            ]
        },

        "by_camera_angle": {},
    }

    ranges = [
        (0, 5),
        (5, 10),
        (10, 15),
        (15, 180),
    ]

    for low, high in ranges:

        selected = [
            r for r in records
            if low <= r["angle"] < high
        ]

        if selected:
            report["by_camera_angle"][
                f"{low}-{high}"
            ] = summarize(selected)

    print()
    print(json.dumps(report, indent=2))

    print()
    print("REFERENCE FEATURE DIAGNOSIS: PASS")


if __name__ == "__main__":
    main()
