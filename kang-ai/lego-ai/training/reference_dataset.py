
import csv
import json
import hashlib

from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader

from dataset import CLASSES, CLASS_TO_IDX


ROOT = Path(__file__).resolve().parents[1]

MANIFEST_DIR = (
    ROOT / "dataset" / "manifests_reference_v2"
)

CACHE_DIR = (
    ROOT / "dataset" / "features_dinov3_v2"
)

MODEL_ID = "facebook/dinov3-vitb16-pretrain-lvd1689m"

MODEL_REVISION = "5931719e67bbdb9737e363e781fb0c67687896bc"

PATCH_COUNT = 1024
HIDDEN_SIZE = 768
SEED = 42

EXPECTED_COUNTS = {
    "train": 2820,
    "val": 600,
    "test": 604,
}

EXPECTED_CLASS_COUNTS = {
    "train": [1410, 442, 634, 334],
    "val": [300, 99, 133, 68],
    "test": [302, 91, 138, 73],
}


# ==================================================
# 1. 파일 해시
# ==================================================

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


# ==================================================
# 2. Reference Dataset
# ==================================================

class ReferenceDataset(Dataset):

    def __init__(self, split):

        assert split in EXPECTED_COUNTS

        self.split = split

        self.manifest_path = (
            MANIFEST_DIR
            / f"{split}_reference.csv"
        )

        self.cache_path = CACHE_DIR / split

        # ------------------------------------------
        # Manifest 불러오기
        # ------------------------------------------

        with open(
            self.manifest_path,
            newline="",
        ) as f:

            self.rows = list(
                csv.DictReader(f)
            )

        assert len(self.rows) == EXPECTED_COUNTS[split]

        # ------------------------------------------
        # Cache Report 검증
        # ------------------------------------------

        with open(
            self.cache_path / "cache_report.json"
        ) as f:

            self.cache_report = json.load(f)

        report = self.cache_report

        assert report["status"] == "PASS"
        assert report["split"] == split
        assert not report["smoke_test"]
        assert report["backbone_frozen"]
        assert not report["augmentation"]

        assert report["model_id"] == MODEL_ID

        assert (
            report["model_revision"]
            == MODEL_REVISION
        )

        assert report["image_count"] == len(self.rows)
        assert report["image_size"] == 512
        assert report["feature_dtype"] == "float16"

        assert report["mean"] == [
            0.485, 0.456, 0.406
        ]

        assert report["std"] == [
            0.229, 0.224, 0.225
        ]

        # Manifest 변경 여부 확인
        assert (
            report["manifest_sha256"]
            == sha256_file(self.manifest_path)
        ), "Manifest hash mismatch"

        # ------------------------------------------
        # Feature Index 불러오기
        # ------------------------------------------

        with open(
            self.cache_path / "index.json"
        ) as f:

            self.index_map = json.load(f)

        expected_index = {
            row["rgb_path"]: i
            for i, row in enumerate(self.rows)
        }

        assert len(expected_index) == len(self.rows)

        assert (
            self.index_map == expected_index
        ), "Feature index mismatch"

        self.row_by_path = {
            row["rgb_path"]: row
            for row in self.rows
        }

        # ------------------------------------------
        # Feature 배열 검증
        # ------------------------------------------

        self.patch_path = (
            self.cache_path / "patch_features.npy"
        )

        self.cls_path = (
            self.cache_path / "cls_features.npy"
        )

        patch_check = np.load(
            self.patch_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        cls_check = np.load(
            self.cls_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        assert patch_check.shape == (
            len(self.rows),
            PATCH_COUNT,
            HIDDEN_SIZE,
        )

        assert cls_check.shape == (
            len(self.rows),
            HIDDEN_SIZE,
        )

        assert patch_check.dtype == np.float16
        assert cls_check.dtype == np.float16

        del patch_check
        del cls_check

        # 실제 접근 시 Memory Map 로딩
        self.patch_features = None
        self.cls_features = None

        # ------------------------------------------
        # Reference 연결 정보 검증
        # ------------------------------------------

        pairs = defaultdict(list)

        self.query_indices = []
        self.reference_indices = []
        self.labels = []

        for row in self.rows:

            assert row["split"] == split
            assert row["quality_status"] == "usable"

            query_path = row["rgb_path"]

            reference_path = row["reference_rgb_path"]

            assert query_path != reference_path

            assert query_path in self.index_map

            assert reference_path in self.index_map

            reference = self.row_by_path[
                reference_path
            ]

            assert reference["class_name"] == "normal"

            assert reference["split"] == split

            assert (
                row["product_id"]
                == reference["product_id"]
            )

            assert (
                row["submodel"]
                == reference["submodel"]
            )

            assert (
                row["step"]
                == reference["step"]
            )

            assert (
                row["pair_id"]
                != reference["pair_id"]
            )

            assert (
                row["reference_pair_id"]
                == reference["pair_id"]
            )

            assert (
                row["reference_group_id"]
                == reference["group_id"]
            )

            label = int(row["class_idx"])

            assert label == CLASS_TO_IDX[
                row["class_name"]
            ]

            self.query_indices.append(
                self.index_map[query_path]
            )

            self.reference_indices.append(
                self.index_map[reference_path]
            )

            self.labels.append(label)

            pairs[row["pair_id"]].append(row)

        # 정상·오류 쌍의 Reference 일치 검사
        for pair_id, members in pairs.items():

            assert len(members) == 2, pair_id

            assert sum(
                r["class_name"] == "normal"
                for r in members
            ) == 1, pair_id

            assert (
                members[0]["reference_rgb_path"]
                == members[1]["reference_rgb_path"]
            ), pair_id

        self.class_counts = Counter(
            self.labels
        )

        assert [
            self.class_counts[i]
            for i in range(len(CLASSES))
        ] == EXPECTED_CLASS_COUNTS[split]

    # ----------------------------------------------
    # Memory Mapping
    # ----------------------------------------------

    def _open_features(self):

        if self.patch_features is None:

            self.patch_features = np.load(
                self.patch_path,
                mmap_mode="r",
                allow_pickle=False,
            )

        if self.cls_features is None:

            self.cls_features = np.load(
                self.cls_path,
                mmap_mode="r",
                allow_pickle=False,
            )

    def __getstate__(self):

        state = self.__dict__.copy()

        state["patch_features"] = None
        state["cls_features"] = None

        return state

    def __len__(self):

        return len(self.rows)

    def __getitem__(self, index):

        self._open_features()

        query_index = self.query_indices[index]

        reference_index = (
            self.reference_indices[index]
        )

        # [1024, 768]
        query = self.patch_features[
            query_index
        ]

        reference = self.patch_features[
            reference_index
        ]

        # [2, 1024, 768]
        features = np.stack(
            [query, reference],
            axis=0,
        )

        features = torch.from_numpy(features)

        label = torch.tensor(
            self.labels[index],
            dtype=torch.long,
        )

        return features, label

    def get_cls_features(self, index):

        self._open_features()

        query_index = self.query_indices[index]

        reference_index = (
            self.reference_indices[index]
        )

        features = np.stack([
            self.cls_features[query_index],
            self.cls_features[reference_index],
        ])

        return torch.from_numpy(features)

    def get_metadata(self, index):

        return dict(self.rows[index])


# ==================================================
# 3. DataLoader
# ==================================================

def create_reference_dataloader(
    split,
    batch_size=16,
    num_workers=0,
):

    dataset = ReferenceDataset(split)

    generator = torch.Generator()

    generator.manual_seed(SEED)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        drop_last=False,
        generator=generator,
    )

    return loader


# ==================================================
# 4. Smoke Test
# ==================================================

def smoke_test():

    for split in ["train", "val"]:

        print()
        print("=" * 60)
        print("REFERENCE DATASET TEST:", split)
        print("=" * 60)

        loader = create_reference_dataloader(
            split=split,
            batch_size=8,
            num_workers=0,
        )

        dataset = loader.dataset

        features, labels = next(iter(loader))

        assert features.shape == (
            8, 2, PATCH_COUNT, HIDDEN_SIZE
        )

        assert features.dtype == torch.float16

        assert labels.shape == (8,)
        assert labels.dtype == torch.long

        assert torch.isfinite(features).all()

        assert torch.all(labels >= 0)
        assert torch.all(labels < len(CLASSES))

        query = features[:, 0]
        reference = features[:, 1]

        assert query.shape == (
            8, PATCH_COUNT, HIDDEN_SIZE
        )

        assert reference.shape == (
            8, PATCH_COUNT, HIDDEN_SIZE
        )

        cls_features = dataset.get_cls_features(0)

        assert cls_features.shape == (
            2, HIDDEN_SIZE
        )

        assert torch.isfinite(cls_features).all()

        print("Dataset size:", len(dataset))

        print("Batches:", len(loader))

        print("Feature batch:", features.shape)

        print("Query shape:", query.shape)

        print("Reference shape:", reference.shape)

        print("CLS pair shape:", cls_features.shape)

        print("Labels:", labels.tolist())

        print("Feature dtype:", features.dtype)

        print()
        print("Class distribution")

        for i, name in enumerate(CLASSES):

            print(
                f"{name:20s}: "
                f"{dataset.class_counts[i]}"
            )

        print()
        print("Sample metadata:")

        sample = dataset.get_metadata(0)

        for key in [
            "step",
            "class_name",
            "rgb_path",
            "reference_rgb_path",
            "reference_angle_deg",
        ]:

            print(f"{key}: {sample[key]}")

        print()
        print("Manifest hash: PASS")
        print("Feature index: PASS")
        print("Reference validation: PASS")
        print("Tensor validation: PASS")

    print()
    print("=" * 60)
    print("REFERENCE DATASET SMOKE TEST: PASS")
    print("=" * 60)


if __name__ == "__main__":

    smoke_test()
