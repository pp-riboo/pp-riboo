
import numpy as np
import torch

from PIL import Image
from torch.utils.data import DataLoader

from reference_dataset import (
    ReferenceDataset,
    ROOT,
    PATCH_COUNT,
    HIDDEN_SIZE,
)


GRID = 32
PATCH = 16
IMAGE_SIZE = 512
SEED = 42


def load_binary_mask(relative_path):

    with Image.open(ROOT / relative_path) as image:
        mask = np.asarray(image)

    if mask.ndim == 3:

        mask = np.any(
            mask[..., :3] != 0,
            axis=-1,
        )

    else:

        mask = mask != 0

    assert mask.shape == (
        IMAGE_SIZE,
        IMAGE_SIZE,
    )

    return mask


def mask_to_patch(mask):

    return mask.reshape(
        GRID,
        PATCH,
        GRID,
        PATCH,
    ).any(
        axis=(1, 3)
    ).reshape(-1)


class LocalizationDataset(ReferenceDataset):

    def __init__(self, split):

        super().__init__(split)

        targets = []
        foregrounds = []

        normal_rows = {}

        # 동일 시점의 정상 이미지 정보 확보
        for row in self.rows:

            if row["class_name"] == "normal":

                normal_rows[row["pair_id"]] = row

        counts = {
            "normal": 0,
            "missing": 0,
            "wrong_position": 0,
            "wrong_rotation": 0,
        }

        for row in self.rows:

            class_name = row["class_name"]

            counts[class_name] += 1

            object_mask = load_binary_mask(
                row["object_mask_path"]
            )

            # --------------------------------------
            # 정상 이미지
            # --------------------------------------

            if class_name == "normal":

                target = np.zeros(
                    (IMAGE_SIZE, IMAGE_SIZE),
                    dtype=bool,
                )

                foreground = object_mask

            # --------------------------------------
            # 오류 이미지
            # --------------------------------------

            else:

                normal_row = normal_rows[
                    row["pair_id"]
                ]

                expected_mask = load_binary_mask(
                    row["paired_normal_target_mask_path"]
                )

                actual_mask = load_binary_mask(
                    row["target_mask_path"]
                )

                if class_name == "missing":

                    assert not actual_mask.any()

                # 올바른 위치 + 잘못된 위치
                target = (
                    expected_mask | actual_mask
                )

                normal_object = load_binary_mask(
                    normal_row["object_mask_path"]
                )

                foreground = (
                    object_mask | normal_object
                )

                assert target.any(), row["pair_id"]

            # --------------------------------------
            # 512x512 -> 32x32 Patch
            # --------------------------------------

            target_patch = mask_to_patch(target)

            foreground_patch = mask_to_patch(
                foreground
            )

            assert target_patch.shape == (
                PATCH_COUNT,
            )

            # 오류 영역은 전체 객체 영역에 포함
            assert not np.any(
                target_patch & ~foreground_patch
            )

            targets.append(target_patch)

            foregrounds.append(foreground_patch)

        self.target_masks = torch.from_numpy(
            np.stack(targets)
        ).float()

        self.foreground_masks = torch.from_numpy(
            np.stack(foregrounds)
        ).bool()

        assert self.target_masks.shape == (
            len(self),
            PATCH_COUNT,
        )

        # 정상은 모두 0
        # 오류는 하나 이상의 Positive Patch
        for i, row in enumerate(self.rows):

            positive = int(
                self.target_masks[i].sum().item()
            )

            if row["class_name"] == "normal":

                assert positive == 0

            else:

                assert positive > 0

        print()
        print("Localization dataset:", split)
        print("Images:", len(self))
        print("Target masks:", self.target_masks.shape)

        print()
        print("Class distribution")

        for name, count in counts.items():

            print(f"{name:20s}: {count}")

        print("Target mask validation: PASS")

    def __getitem__(self, index):

        features, label = super().__getitem__(index)

        return (
            features,
            label,
            self.target_masks[index],
            self.foreground_masks[index],
        )


def create_localization_dataloader(
    split,
    batch_size=16,
    num_workers=0,
):

    dataset = LocalizationDataset(split)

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


def smoke_test():

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)

    for split in ["train", "val"]:

        loader = create_localization_dataloader(
            split,
            batch_size=8,
            num_workers=0,
        )

        features, labels, masks, foregrounds = (
            next(iter(loader))
        )

        assert features.shape == (
            8, 2, PATCH_COUNT, HIDDEN_SIZE
        )

        assert masks.shape == (8, PATCH_COUNT)

        assert foregrounds.shape == (
            8, PATCH_COUNT
        )

        assert torch.isfinite(features).all().item()

        print()
        print("Split:", split)
        print("Feature shape:", features.shape)
        print("Labels:", labels.tolist())
        print("Mask shape:", masks.shape)

        print(
            "Positive patches:",
            masks.sum(dim=1).int().tolist(),
        )

        # 전체 클래스별 오류 Patch 통계
        dataset = loader.dataset

        for name in [
            "normal",
            "missing",
            "wrong_position",
            "wrong_rotation",
        ]:

            indices = [
                i for i, row in enumerate(dataset.rows)
                if row["class_name"] == name
            ]

            values = dataset.target_masks[
                indices
            ].sum(dim=1)

            print(
                f"{name:20s} "
                f"min={values.min().item():.0f} "
                f"mean={values.mean().item():.2f} "
                f"max={values.max().item():.0f}"
            )

    print()
    print("LOCALIZATION DATASET SMOKE TEST: PASS")


if __name__ == "__main__":

    smoke_test()
