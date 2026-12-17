
import csv
import json
from pathlib import Path
from collections import Counter

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


# ==================================================
# 1. 기본 설정
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

MANIFEST_DIR = ROOT / "dataset" / "manifests_v2"

IMAGE_SIZE = 512
SEED = 42

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CLASSES = (
    "normal",
    "missing",
    "wrong_position",
    "wrong_rotation",
)

CLASS_TO_IDX = {
    name: idx
    for idx, name in enumerate(CLASSES)
}

EXPECTED_COUNTS = {
    "train": 2820,
    "val": 600,
    "test": 604,
}


# ==================================================
# 2. 이미지 전처리
# ==================================================

def build_transform(split):

    operations = []

    if split == "train":

        operations.append(
            transforms.ColorJitter(
                brightness=0.1,
                contrast=0.1,
            )
        )

    operations.extend([
        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])

    return transforms.Compose(operations)


# ==================================================
# 3. LEGO Dataset
# ==================================================

class LegoDataset(Dataset):

    def __init__(
        self,
        split,
        transform=None,
        validate_files=False,
    ):

        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split: {split}")

        self.split = split

        self.manifest_path = (
            MANIFEST_DIR / f"{split}_images.csv"
        )

        with open(
            self.manifest_path,
            encoding="utf-8",
            newline="",
        ) as f:

            self.rows = list(csv.DictReader(f))

        self.transform = (
            transform
            if transform is not None
            else build_transform(split)
        )

        self.class_counts = Counter()

        self.validate_manifest(validate_files)

    # ----------------------------------------------
    # Manifest 검증
    # ----------------------------------------------

    def validate_manifest(self, validate_files):

        expected = EXPECTED_COUNTS[self.split]

        if len(self.rows) != expected:
            raise RuntimeError(
                f"{self.split}: expected {expected}, "
                f"got {len(self.rows)}"
            )

        paths = set()

        for row in self.rows:

            if row["split"] != self.split:
                raise RuntimeError("Split mismatch")

            class_name = row["class_name"]
            class_idx = int(row["class_idx"])

            if CLASS_TO_IDX[class_name] != class_idx:
                raise RuntimeError(
                    f"Class index mismatch: {class_name}"
                )

            if row["quality_status"] != "usable":
                raise RuntimeError(
                    "Non-usable image in manifest"
                )

            rgb_path = row["rgb_path"]

            if rgb_path in paths:
                raise RuntimeError(
                    f"Duplicate image: {rgb_path}"
                )

            paths.add(rgb_path)

            self.class_counts[class_name] += 1

            if validate_files:

                for key in (
                    "rgb_path",
                    "annotation_path",
                    "instance_mask_path",
                    "object_mask_path",
                    "target_mask_path",
                ):

                    path = ROOT / row[key]

                    if not path.is_file():
                        raise FileNotFoundError(path)

    # ----------------------------------------------
    # 데이터 개수
    # ----------------------------------------------

    def __len__(self):

        return len(self.rows)

    # ----------------------------------------------
    # 이미지 및 정답 반환
    # ----------------------------------------------

    def __getitem__(self, index):

        row = self.rows[index]

        image_path = ROOT / row["rgb_path"]

        label = int(row["class_idx"])

        with Image.open(image_path) as img:

            image = img.convert("RGB")

        if image.size != (IMAGE_SIZE, IMAGE_SIZE):

            raise ValueError(
                f"Invalid image size: {image_path}"
            )

        image = self.transform(image)

        label = torch.tensor(
            label,
            dtype=torch.long,
        )

        return image, label

    # ----------------------------------------------
    # 추가 정보 조회
    # ----------------------------------------------

    def get_metadata(self, index):

        return dict(self.rows[index])


# ==================================================
# 4. DataLoader 생성
# ==================================================

def create_dataloader(
    split,
    batch_size=32,
    num_workers=2,
    validate_files=False,
):

    dataset = LegoDataset(
        split=split,
        validate_files=validate_files,
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
        drop_last=False,
        generator=generator,
    )

    return loader


# ==================================================
# 5. 클래스 가중치 로딩
# ==================================================

def load_class_weights(device=None):

    path = MANIFEST_DIR / "class_weights.json"

    with open(path, encoding="utf-8") as f:

        weights = json.load(f)

    tensor = torch.tensor(
        [weights[name] for name in CLASSES],
        dtype=torch.float32,
    )

    if device is not None:

        tensor = tensor.to(device)

    return tensor


# ==================================================
# 6. Dataset 및 DataLoader 테스트
# ==================================================

def main():

    print("=" * 60)
    print("LEGO DATASET TEST")
    print("=" * 60)

    total = 0

    expected_classes = {
        "train": [1410, 442, 634, 334],
        "val": [300, 99, 133, 68],
        "test": [302, 91, 138, 73],
    }

    for split in ("train", "val", "test"):

        print()
        print(split.upper())
        print("-" * 60)

        loader = create_dataloader(
            split=split,
            batch_size=8,
            num_workers=2,
            validate_files=True,
        )

        dataset = loader.dataset

        total += len(dataset)

        print("Images:", len(dataset))
        print("Batches:", len(loader))

        actual_counts = [
            dataset.class_counts[name]
            for name in CLASSES
        ]

        assert actual_counts == expected_classes[split]

        print("Class distribution:")

        for name in CLASSES:

            print(
                f"  {name:20s}: "
                f"{dataset.class_counts[name]}"
            )

        # 실제 이미지 Batch 로딩
        iterator = iter(loader)

        images, labels = next(iterator)

        print("Image shape:", images.shape)
        print("Label shape:", labels.shape)
        print("Image dtype:", images.dtype)
        print("Label dtype:", labels.dtype)

        print("Image min:", images.min().item())
        print("Image max:", images.max().item())
        print("Labels:", labels.tolist())

        assert images.shape == (8, 3, 512, 512)
        assert labels.shape == (8,)
        assert images.dtype == torch.float32
        assert labels.dtype == torch.int64

        assert torch.isfinite(images).all().item()

        assert labels.min().item() >= 0
        assert labels.max().item() <= 3

        print("File paths: PASS")
        print("Class distribution: PASS")
        print("DataLoader: PASS")

        del iterator
        del loader

    # ----------------------------------------------
    # 클래스 가중치 검증
    # ----------------------------------------------

    print()
    print("CLASS WEIGHTS")
    print("-" * 60)

    weights = load_class_weights()

    expected_weights = torch.tensor([
        2820 / (4 * count)
        for count in expected_classes["train"]
    ])

    assert torch.allclose(
        weights,
        expected_weights,
        atol=1e-6,
    )

    for name, weight in zip(CLASSES, weights):

        print(f"{name:20s}: {weight.item():.6f}")

    assert total == 4024

    print()
    print("=" * 60)
    print("Total images:", total)
    print("Manifest validation: PASS")
    print("Class weights: PASS")
    print("Final status: PASS")
    print("=" * 60)


if __name__ == "__main__":
    main()
