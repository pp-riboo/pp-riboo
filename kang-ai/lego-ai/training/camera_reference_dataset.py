
import json
import math

import numpy as np
import torch

from torch.utils.data import DataLoader

from reference_dataset import (
    ReferenceDataset,
    ROOT,
    PATCH_COUNT,
    HIDDEN_SIZE,
)

CAMERA_DIM = 11
SEED = 42


# ==================================================
# 1. 상대 카메라 자세 계산
# ==================================================

def calculate_camera_features(query, reference):

    query_matrix = np.asarray(
        query["world_to_camera_opencv"],
        dtype=np.float64,
    ).reshape(4, 4)

    reference_matrix = np.asarray(
        reference["world_to_camera_opencv"],
        dtype=np.float64,
    ).reshape(4, 4)

    # Reference 카메라 좌표계 -> Query 카메라 좌표계
    relative_matrix = (
        query_matrix @ np.linalg.inv(reference_matrix)
    )

    rotation = relative_matrix[:3, :3]
    translation = relative_matrix[:3, 3]

    # 상대 회전 행렬의 첫 두 열
    rotation_6d = rotation[:, :2].T.reshape(-1)

    query_distance = float(query["distance"])
    reference_distance = float(reference["distance"])

    assert query_distance > 0
    assert reference_distance > 0

    # 모델 크기 및 촬영 거리의 영향을 줄임
    translation = translation / reference_distance

    log_distance_ratio = math.log(
        query_distance / reference_distance
    )

    # 카메라 촬영 방향 벡터
    query_direction = (
        np.asarray(query["location"], dtype=np.float64)
        - np.asarray(query["target"], dtype=np.float64)
    )

    reference_direction = (
        np.asarray(reference["location"], dtype=np.float64)
        - np.asarray(reference["target"], dtype=np.float64)
    )

    query_direction /= np.linalg.norm(query_direction)

    reference_direction /= np.linalg.norm(
        reference_direction
    )

    cosine = np.clip(
        np.dot(query_direction, reference_direction),
        -1.0,
        1.0,
    )

    angle_deg = math.degrees(math.acos(cosine))

    # 총 11차원
    features = np.concatenate([
        rotation_6d,
        translation,
        [log_distance_ratio],
        [angle_deg / 180.0],
    ]).astype(np.float32)

    assert features.shape == (CAMERA_DIM,)
    assert np.isfinite(features).all()

    return features, angle_deg


# ==================================================
# 2. Camera-conditioned Dataset
# ==================================================

class CameraReferenceDataset(ReferenceDataset):

    def __init__(self, split):

        super().__init__(split)

        camera_cache = {}
        camera_features = []
        pair_features = {}
        angles = []

        def load_camera(relative_path):

            if relative_path not in camera_cache:

                with open(ROOT / relative_path) as f:
                    annotation = json.load(f)

                camera_cache[relative_path] = (
                    annotation["camera"]
                )

            return camera_cache[relative_path]

        for row in self.rows:

            query_camera = load_camera(
                row["annotation_path"]
            )

            reference_camera = load_camera(
                row["reference_annotation_path"]
            )

            features, angle_deg = (
                calculate_camera_features(
                    query_camera,
                    reference_camera,
                )
            )

            expected_angle = float(
                row["reference_angle_deg"]
            )

            assert abs(
                angle_deg - expected_angle
            ) < 0.01, (
                f"Camera angle mismatch: {row['pair_id']}"
            )

            pair_id = row["pair_id"]

            # 정상/오류 Query의 카메라 입력은 동일해야 함.
            # 카메라 정보만으로 정상과 오류를 구분하는
            # 데이터 편향을 방지.
            if pair_id in pair_features:

                assert np.allclose(
                    features,
                    pair_features[pair_id],
                    atol=1e-6,
                    rtol=1e-6,
                ), f"Camera pair mismatch: {pair_id}"

            else:
                pair_features[pair_id] = features

            camera_features.append(features)
            angles.append(angle_deg)

        self.camera_features = torch.from_numpy(
            np.stack(camera_features)
        )

        self.camera_angles = np.asarray(angles)

        assert self.camera_features.shape == (
            len(self),
            CAMERA_DIM,
        )

        assert torch.isfinite(
            self.camera_features
        ).all().item()

        assert len(pair_features) * 2 == len(self)

        print(f"\nCamera dataset: {split}")
        print("Images:", len(self))
        print("Pairs:", len(pair_features))
        print("Camera features:", self.camera_features.shape)
        print("Unique annotations:", len(camera_cache))
        print("Mean angle:", self.camera_angles.mean())
        print("Max angle:", self.camera_angles.max())
        print("Camera pair consistency: PASS")

    def __getitem__(self, index):

        features, label = super().__getitem__(index)

        assert features.shape == (
            2,
            PATCH_COUNT,
            HIDDEN_SIZE,
        )

        camera = self.camera_features[index]

        # 기존 run_epoch()의 Tensor 입력 구조를 유지하기
        # 위해 카메라 정보를 추가 Token에 저장.
        # 실제 이미지 Patch와는 별도로 처리됨.
        packed = torch.zeros(
            (2, PATCH_COUNT + 1, HIDDEN_SIZE),
            dtype=features.dtype,
        )

        packed[:, :PATCH_COUNT, :] = features

        packed[0, PATCH_COUNT, :CAMERA_DIM] = (
            camera.to(features.dtype)
        )

        return packed, label


# ==================================================
# 3. DataLoader
# ==================================================

def create_camera_dataloader(
    split,
    batch_size=16,
    num_workers=0,
):

    dataset = CameraReferenceDataset(split)

    generator = torch.Generator()
    generator.manual_seed(SEED)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
        drop_last=False,
        generator=generator,
    )


# ==================================================
# 4. Smoke Test
# ==================================================

def smoke_test():

    for split in ["train", "val"]:

        loader = create_camera_dataloader(
            split,
            batch_size=8,
            num_workers=0,
        )

        features, labels = next(iter(loader))

        camera = features[
            :, 0, PATCH_COUNT, :CAMERA_DIM
        ]

        assert features.shape == (
            8, 2, 1025, 768
        )

        assert camera.shape == (8, 11)

        assert torch.isfinite(features).all().item()

        print("\nSplit:", split)
        print("Input shape:", features.shape)
        print("Camera shape:", camera.shape)
        print("Labels:", labels)
        print("Camera sample:", camera[0].float())
        print("Batches:", len(loader))

    print("\nCAMERA DATASET SMOKE TEST: PASS")


if __name__ == "__main__":
    smoke_test()
