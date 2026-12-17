
import os

os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

import argparse
import csv
import json
import hashlib
import shutil
import tempfile
import time

from pathlib import Path

import numpy as np
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import AutoModel

from train_resnet18 import get_device, set_seed


ROOT = Path(__file__).resolve().parents[1]

MANIFEST_DIR = (
    ROOT / "dataset" / "manifests_reference_v2"
)

CACHE_DIR = (
    ROOT / "dataset" / "features_dinov3_v2"
)

MODEL_ID = "facebook/dinov3-vitb16-pretrain-lvd1689m"

MODEL_REVISION = "5931719e67bbdb9737e363e781fb0c67687896bc"

IMAGE_SIZE = 512
HIDDEN_SIZE = 768
PATCH_COUNT = 1024
REGISTER_COUNT = 4

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

SEED = 42

EXPECTED_COUNTS = {
    "train": 2820,
    "val": 600,
    "test": 604,
}


# ==================================================
# 1. 실행 옵션
# ==================================================

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "val", "test"],
        default=["train", "val"],
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    return parser.parse_args()


# ==================================================
# 2. Manifest 로딩 및 검사
# ==================================================

def load_rows(split):

    path = (
        MANIFEST_DIR
        / f"{split}_reference.csv"
    )

    with open(path, newline="") as f:

        rows = list(csv.DictReader(f))

    assert len(rows) == EXPECTED_COUNTS[split]

    assert all(
        r["split"] == split
        for r in rows
    )

    assert all(
        r["quality_status"] == "usable"
        for r in rows
    )

    paths = [r["rgb_path"] for r in rows]

    assert len(paths) == len(set(paths))

    normal_paths = {
        r["rgb_path"]
        for r in rows
        if r["class_name"] == "normal"
    }

    assert all(
        r["reference_rgb_path"] in normal_paths
        for r in rows
    )

    assert all(
        r["rgb_path"] != r["reference_rgb_path"]
        for r in rows
    )

    return rows, path


# ==================================================
# 3. Feature 추출용 Dataset
# ==================================================

class FeatureExtractionDataset(Dataset):

    def __init__(self, rows):

        self.rows = rows

        # 고정된 전처리
        # Feature Cache의 재현성을 위해
        # Random Augmentation은 적용하지 않음
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=MEAN,
                std=STD,
            ),
        ])

    def __len__(self):

        return len(self.rows)

    def __getitem__(self, index):

        row = self.rows[index]

        path = ROOT / row["rgb_path"]

        with Image.open(path) as image:

            image = image.convert("RGB")

            assert image.size == (
                IMAGE_SIZE,
                IMAGE_SIZE,
            ), str(path)

            tensor = self.transform(image)

        return tensor, index


# ==================================================
# 4. Manifest 해시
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
# 5. Split별 Feature Cache 생성
# ==================================================

def cache_split(
    model,
    device,
    split,
    args,
    cache_root,
):

    rows, manifest_path = load_rows(split)

    if args.smoke:

        rows = rows[:32]

    count = len(rows)

    output_dir = cache_root / split

    if output_dir.exists():

        raise FileExistsError(
            f"Cache already exists: {output_dir}"
        )

    # CLS + Patch 특징의 예상 용량
    required_bytes = (
        count
        * (PATCH_COUNT + 1)
        * HIDDEN_SIZE
        * 2
    )

    free_bytes = shutil.disk_usage(
        cache_root
    ).free

    if free_bytes < required_bytes * 1.1:

        raise RuntimeError(
            "Insufficient disk space"
        )

    temp_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{split}_",
            dir=cache_root,
        )
    )

    start_time = time.time()

    try:

        dataset = FeatureExtractionDataset(rows)

        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=True,
            persistent_workers=args.workers > 0,
            drop_last=False,
        )

        # ------------------------------------------
        # 디스크 기반 NumPy 배열 생성
        # ------------------------------------------

        cls_cache = np.lib.format.open_memmap(
            temp_dir / "cls_features.npy",
            mode="w+",
            dtype=np.float16,
            shape=(
                count,
                HIDDEN_SIZE,
            ),
        )

        patch_cache = np.lib.format.open_memmap(
            temp_dir / "patch_features.npy",
            mode="w+",
            dtype=np.float16,
            shape=(
                count,
                PATCH_COUNT,
                HIDDEN_SIZE,
            ),
        )

        print()
        print("=" * 60)
        print("Caching split:", split)
        print("Images:", count)
        print("Batch size:", args.batch_size)
        print(
            "Expected size:",
            round(required_bytes / 1024**3, 3),
            "GiB",
        )
        print("=" * 60)

        torch.cuda.reset_peak_memory_stats()

        processed = 0

        # ------------------------------------------
        # DINOv3 Feature 추출
        # ------------------------------------------

        with torch.inference_mode():

            for batch_idx, (images, indices) in enumerate(
                loader,
                start=1,
            ):

                images = images.to(
                    device,
                    non_blocking=True,
                )

                batch_count = images.shape[0]

                with torch.autocast(
                    "cuda",
                    dtype=torch.float16,
                ):

                    outputs = model(
                        pixel_values=images
                    )

                tokens = outputs.last_hidden_state

                assert tokens.shape == (
                    batch_count,
                    1029,
                    HIDDEN_SIZE,
                )

                # CLS Token
                cls_features = tokens[:, 0, :]

                # CLS 및 Register Token 제외
                patch_features = tokens[
                    :, 1 + REGISTER_COUNT:, :
                ]

                assert patch_features.shape == (
                    batch_count,
                    PATCH_COUNT,
                    HIDDEN_SIZE,
                )

                cls_features = cls_features.to(
                    torch.float16
                )

                patch_features = patch_features.to(
                    torch.float16
                )

                assert torch.isfinite(
                    cls_features
                ).all().item()

                assert torch.isfinite(
                    patch_features
                ).all().item()

                index_array = indices.numpy()

                # Feature와 Manifest 순서 일치 확인
                assert np.array_equal(
                    index_array,
                    np.arange(
                        processed,
                        processed + batch_count,
                    ),
                )

                # GPU → CPU → 디스크
                cls_cache[index_array] = (
                    cls_features.cpu().numpy()
                )

                patch_cache[index_array] = (
                    patch_features.cpu().numpy()
                )

                processed += batch_count

                if (
                    batch_idx % 10 == 0
                    or processed == count
                ):

                    print(
                        f"Batch {batch_idx}/{len(loader)}"
                        f" | Images {processed}/{count}"
                    )

        assert processed == count

        # ------------------------------------------
        # 디스크 저장 완료
        # ------------------------------------------

        cls_cache.flush()
        patch_cache.flush()

        del cls_cache
        del patch_cache

        # ------------------------------------------
        # Feature 파일 재검증
        # ------------------------------------------

        cls_check = np.load(
            temp_dir / "cls_features.npy",
            mmap_mode="r",
            allow_pickle=False,
        )

        patch_check = np.load(
            temp_dir / "patch_features.npy",
            mmap_mode="r",
            allow_pickle=False,
        )

        assert cls_check.shape == (
            count,
            HIDDEN_SIZE,
        )

        assert patch_check.shape == (
            count,
            PATCH_COUNT,
            HIDDEN_SIZE,
        )

        assert cls_check.dtype == np.float16
        assert patch_check.dtype == np.float16

        # 처음과 마지막 데이터 확인
        for i in [0, count - 1]:

            assert np.isfinite(
                cls_check[i]
            ).all()

            assert np.isfinite(
                patch_check[i]
            ).all()

        del cls_check
        del patch_check

        # ------------------------------------------
        # 이미지 경로 → Feature Index 매핑
        # ------------------------------------------

        index_map = {
            row["rgb_path"]: i
            for i, row in enumerate(rows)
        }

        with open(
            temp_dir / "index.json",
            "w",
        ) as f:

            json.dump(
                index_map,
                f,
                indent=2,
            )

        elapsed = time.time() - start_time

        peak_memory = (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )

        report = {
            "split": split,
            "smoke_test": args.smoke,

            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "backbone_frozen": True,

            "manifest_path": str(
                manifest_path.relative_to(ROOT)
            ),

            "manifest_sha256": sha256_file(
                manifest_path
            ),

            "image_count": count,
            "image_size": IMAGE_SIZE,

            "mean": MEAN,
            "std": STD,

            "augmentation": False,

            "cls_shape": [
                count,
                HIDDEN_SIZE,
            ],

            "patch_shape": [
                count,
                PATCH_COUNT,
                HIDDEN_SIZE,
            ],

            "feature_dtype": "float16",

            "batch_size": args.batch_size,

            "expected_feature_size_gib":
                required_bytes / 1024**3,

            "elapsed_seconds": elapsed,

            "peak_gpu_memory_mib":
                peak_memory,

            "status": "PASS",
        }

        with open(
            temp_dir / "cache_report.json",
            "w",
        ) as f:

            json.dump(
                report,
                f,
                indent=2,
            )

        # 완료된 Cache만 최종 경로에 배치
        temp_dir.rename(output_dir)

        print()
        print("CACHE COMPLETE")
        print("-" * 60)

        print("Split:", split)
        print("Cached images:", count)
        print("CLS shape:", report["cls_shape"])
        print("Patch shape:", report["patch_shape"])
        print(f"Elapsed: {elapsed:.2f} seconds")
        print(f"Peak GPU memory: {peak_memory:.2f} MiB")
        print("Output:", output_dir)
        print("Final status: PASS")

    except BaseException:

        # 불완전하게 생성된 Cache 정리
        if temp_dir.exists():

            shutil.rmtree(temp_dir)

        raise


# ==================================================
# 6. 메인
# ==================================================

def main():

    args = parse_args()

    assert args.batch_size > 0
    assert args.workers >= 0

    set_seed(SEED)

    device = get_device()

    if args.smoke:

        cache_root = (
            ROOT / "dataset"
            / "features_dinov3_v2_smoke"
        )

        splits = ["train"]

    else:

        cache_root = CACHE_DIR

        splits = args.splits

    cache_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Loading frozen DINOv3...")

    model = AutoModel.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        local_files_only=True,
    )

    model.requires_grad_(False)

    model = model.to(device)

    model.eval()

    assert model.config.hidden_size == HIDDEN_SIZE

    assert model.config.patch_size == 16

    assert (
        model.config.num_register_tokens
        == REGISTER_COUNT
    )

    assert (
        model.config._commit_hash
        == MODEL_REVISION
    )

    assert all(
        not p.requires_grad
        for p in model.parameters()
    )

    for split in splits:

        cache_split(
            model,
            device,
            split,
            args,
            cache_root,
        )


if __name__ == "__main__":

    main()
