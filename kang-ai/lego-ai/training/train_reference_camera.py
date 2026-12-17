
import argparse
import json
import math
import time
from camera_reference_dataset import (
    create_camera_dataloader,
    CAMERA_DIM,
)

from train_reference_local import (
    ReferenceLocalMatchingClassifier as BaseLocalMatchingClassifier,
)

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import (
    CLASSES,
    CLASS_TO_IDX,
    load_class_weights,
)

from reference_dataset import (
    create_reference_dataloader,
    MODEL_ID,
    MODEL_REVISION,
    PATCH_COUNT,
    HIDDEN_SIZE,
)

from train_resnet18 import (
    set_seed,
    get_device,
    run_epoch,
)


ROOT = Path(__file__).resolve().parents[1]

ARCHITECTURE = "dinov3_reference_camera_r2"

SEED = 42


# ==================================================
# 1. 실행 옵션
# ==================================================

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)

    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.2)

    parser.add_argument("--run-name", required=True)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--camera-mode", choices=["real", "zero"], default="real",)

    return parser.parse_args()


# ==================================================
# 2. Reference-conditioned 모델
# ==================================================



class CameraConditionedClassifier(
    BaseLocalMatchingClassifier
):

    def __init__(
        self,
        top_k=32,
        dropout=0.2,
        camera_mode="real",
    ):

        super().__init__(
            top_k=top_k,
            dropout=dropout,
        )

        assert camera_mode in ["real", "zero"]

        self.camera_mode = camera_mode

        # 기존 C-2의 최종 분류기 제거.
        # 192차원 Matching Feature를 직접 반환.
        self.classifier = nn.Identity()

        # 카메라 정보 인코딩
        self.camera_encoder = nn.Sequential(

            nn.Linear(CAMERA_DIM, 32),

            nn.GELU(),

            nn.Linear(32, 16),

            nn.GELU(),
        )

        # 이미지 Matching Feature: 192
        # Camera Feature: 16
        # Total: 208
        self.fusion_classifier = nn.Sequential(

            nn.Dropout(dropout),

            nn.Linear(208, len(CLASSES)),
        )

    def forward(self, features):

        assert features.ndim == 4

        assert features.shape[1:] == (
            2,
            PATCH_COUNT + 1,
            HIDDEN_SIZE,
        )

        # ------------------------------------------
        # 1. 이미지 Patch Feature 분리
        # ------------------------------------------

        image_features = features[
            :, :, :PATCH_COUNT, :
        ].contiguous()

        # ------------------------------------------
        # 2. 카메라 Feature 분리
        # ------------------------------------------

        camera_features = features[
            :, 0, PATCH_COUNT, :CAMERA_DIM
        ].float()

        # 통제 실험에서는 카메라 정보 제거
        if self.camera_mode == "zero":

            camera_features = torch.zeros_like(
                camera_features
            )

        # ------------------------------------------
        # 3. 기존 C-2 Local Matching
        # ------------------------------------------

        matching_features = super().forward(
            image_features
        )

        assert matching_features.shape[1] == 192

        # ------------------------------------------
        # 4. Camera Feature Encoding
        # ------------------------------------------

        camera_encoded = self.camera_encoder(
            camera_features
        )

        assert camera_encoded.shape[1] == 16

        # ------------------------------------------
        # 5. Feature Fusion
        # ------------------------------------------

        combined = torch.cat(
            [
                matching_features,
                camera_encoded,
            ],
            dim=1,
        )

        assert combined.shape[1] == 208

        # ------------------------------------------
        # 6. 오류 유형 분류
        # ------------------------------------------

        logits = self.fusion_classifier(
            combined
        )

        return logits


# ==================================================
# 3. JSON 저장
# ==================================================

def save_json(path, data):

    temp_path = path.with_suffix(".tmp")

    with open(temp_path, "w") as f:

        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
        )

    temp_path.replace(path)


# ==================================================
# 4. 체크포인트 저장
# ==================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    epoch,
    val_metrics,
    args,
    cache_metadata,
):

    checkpoint = {

        "architecture": ARCHITECTURE,

        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,

        "backbone_frozen": True,
        "feature_cache": True,

        "feature_type": "camera_conditioned_local_matching",

        "camera_dim": CAMERA_DIM,

        "camera_mode": model.camera_mode,

        "local_radius": model.local_radius,

        "patch_count": PATCH_COUNT,
        "hidden_size": HIDDEN_SIZE,

        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "scaler_state_dict": scaler.state_dict(),

        "validation_metrics": val_metrics,

        "classes": list(CLASSES),

        "class_to_idx": CLASS_TO_IDX,

        "cache_metadata": cache_metadata,

        "seed": SEED,

        "config": vars(args),
    }

    temp_path = path.with_suffix(".tmp")

    torch.save(checkpoint, temp_path)

    temp_path.replace(path)


# ==================================================
# 5. 모델 검증
# ==================================================

def validate_model(model, loader, device, amp_enabled):

    features, labels = next(iter(loader))

    features = features.to(device)

    labels = labels.to(device)

    model.eval()

    with torch.inference_mode():

        with torch.autocast(
            "cuda",
            dtype=torch.float16,
            enabled=amp_enabled,
        ):

            logits = model(features)

    assert logits.shape == (
        features.shape[0],
        len(CLASSES),
    )

    assert torch.isfinite(logits).all().item()

    print("Input shape:", features.shape)

    print("Label shape:", labels.shape)

    print("Output shape:", logits.shape)

    print("Model forward test: PASS")


# ==================================================
# 6. Main
# ==================================================

def main():

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)

    args = parse_args()
    args = parse_args()

    assert args.epochs > 0
    assert args.batch_size > 0
    assert args.workers >= 0
    assert args.patience > 0
    assert args.lr > 0
    assert args.weight_decay >= 0
    assert 0 <= args.dropout < 1
    assert 1 <= args.top_k <= PATCH_COUNT

    set_seed(SEED)

    device = get_device()

    amp_enabled = not args.no_amp

    checkpoint_dir = (

        ROOT / "checkpoints"

        / "reference_dinov3"

        / args.run_name
    )

    result_dir = (

        ROOT / "results"

        / "reference_dinov3"

        / args.run_name
    )

    if checkpoint_dir.exists() or result_dir.exists():

        raise FileExistsError(
            "Run name already exists. "
            "Use a different --run-name."
        )

    # ----------------------------------------------
    # Dataset / DataLoader
    # ----------------------------------------------

    train_loader = create_camera_dataloader(
        split="train",
        batch_size=args.batch_size,
        num_workers=args.workers,
    )

    val_loader = create_camera_dataloader(
        split="val",
        batch_size=args.batch_size,
        num_workers=args.workers,
    )

    assert len(train_loader.dataset) == 2820

    assert len(val_loader.dataset) == 600

    cache_metadata = {

        "train": train_loader.dataset.cache_report,

        "val": val_loader.dataset.cache_report,
    }

    # ----------------------------------------------
    # 모델 초기화
    # ----------------------------------------------

    model = CameraConditionedClassifier(
        top_k=args.top_k,
        dropout=args.dropout,
        camera_mode=args.camera_mode,
    ).to(device)

    trainable_params = sum(

        p.numel()

        for p in model.parameters()

        if p.requires_grad
    )

    assert trainable_params == 53044


    validate_model(
        model,
        val_loader,
        device,
        amp_enabled,
    )

    # ----------------------------------------------
    # Loss / Optimizer
    # ----------------------------------------------

    criterion = nn.CrossEntropyLoss(

        weight=load_class_weights(device)
    )

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=args.lr,

        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(

        optimizer,

        T_max=args.epochs,

        eta_min=1e-6,
    )

    scaler = torch.amp.GradScaler(

        "cuda",

        enabled=amp_enabled,
    )

    # ----------------------------------------------
    # 저장 경로 생성
    # ----------------------------------------------

    checkpoint_dir.mkdir(parents=True)

    result_dir.mkdir(parents=True)

    save_json(

        result_dir / "config.json",

        {

            **vars(args),

            "architecture": ARCHITECTURE,

            "model_id": MODEL_ID,

            "model_revision": MODEL_REVISION,

            "trainable_parameters": trainable_params,

            "feature_cache": True,

            "cache_metadata": cache_metadata,
        },
    )

    print()
    print("=" * 60)
    print("REFERENCE CAMERA CONDITIONED TRAINING")
    print("=" * 60)

    print("Camera mode:", args.camera_mode)
    print("Camera dimensions:", CAMERA_DIM)

    print("Device:", device)

    print("Device:", device)

    print("Train images:", len(train_loader.dataset))

    print("Val images:", len(val_loader.dataset))

    print("Trainable parameters:", trainable_params)

    print("Batch size:", args.batch_size)

    print("Epochs:", args.epochs)

    print("Top-K:", args.top_k)

    print("Dropout:", args.dropout)

    print("AMP:", amp_enabled)

    print("DINOv3 runtime inference: OFF")

    # ----------------------------------------------
    # 학습 변수
    # ----------------------------------------------

    history = []

    best_f1 = -1.0

    best_epoch = 0

    best_metrics = None

    patience_counter = 0

    start_time = time.time()

    # ----------------------------------------------
    # Epoch 반복
    # ----------------------------------------------

    for epoch in range(1, args.epochs + 1):

        print()
        print("=" * 60)
        print(f"Epoch {epoch}/{args.epochs}")
        print("=" * 60)

        current_lr = optimizer.param_groups[0]["lr"]

        torch.cuda.reset_peak_memory_stats()

        # Train
        train_metrics = run_epoch(

            model=model,

            loader=train_loader,

            criterion=criterion,

            device=device,

            amp_enabled=amp_enabled,

            optimizer=optimizer,

            scaler=scaler,
        )

        # Validation
        with torch.inference_mode():

            val_metrics = run_epoch(

                model=model,

                loader=val_loader,

                criterion=criterion,

                device=device,

                amp_enabled=amp_enabled,
            )

        assert train_metrics["samples"] == 2820

        assert val_metrics["samples"] == 600

        peak_memory = (

            torch.cuda.max_memory_allocated()

            / 1024**2
        )

        scheduler.step()

        history.append({

            "epoch": epoch,

            "learning_rate": current_lr,

            "train": train_metrics,

            "val": val_metrics,

            "peak_gpu_memory_mib": peak_memory,
        })

        print()
        print("EPOCH SUMMARY")
        print("-" * 60)

        print(f"Train Loss: {train_metrics['loss']:.4f}")

        print(
            f"Train Acc: "
            f"{train_metrics['accuracy']*100:.2f}%"
        )

        print(
            f"Train F1: "
            f"{train_metrics['macro_f1']:.4f}"
        )

        print(f"Val Loss: {val_metrics['loss']:.4f}")

        print(
            f"Val Acc: "
            f"{val_metrics['accuracy']*100:.2f}%"
        )

        print(
            f"Val F1: "
            f"{val_metrics['macro_f1']:.4f}"
        )

        print(
            f"False Normal Rate: "
            f"{val_metrics['false_normal_rate']*100:.2f}%"
        )

        print(f"Peak GPU Memory: {peak_memory:.2f} MiB")

        print()
        print("Validation Class F1")

        for name in CLASSES:

            print(
                f"{name:20s}: "
                f"{val_metrics['class_f1'][name]:.4f}"
            )

        # ------------------------------------------
        # Best checkpoint
        # ------------------------------------------

        if val_metrics["macro_f1"] > best_f1:

            best_f1 = val_metrics["macro_f1"]

            best_epoch = epoch

            best_metrics = val_metrics

            patience_counter = 0

            save_checkpoint(

                checkpoint_dir / "best.pt",

                model,

                optimizer,

                scheduler,

                scaler,

                epoch,

                val_metrics,

                args,

                cache_metadata,
            )

            print("Best checkpoint updated")

        else:

            patience_counter += 1

            print(
                f"No improvement: "
                f"{patience_counter}/{args.patience}"
            )

        # Last checkpoint
        save_checkpoint(

            checkpoint_dir / "last.pt",

            model,

            optimizer,

            scheduler,

            scaler,

            epoch,

            val_metrics,

            args,

            cache_metadata,
        )

        save_json(

            result_dir / "history.json",

            history,
        )

        if patience_counter >= args.patience:

            print("Early stopping triggered")

            break

    # ----------------------------------------------
    # 학습 결과 저장
    # ----------------------------------------------

    total_seconds = time.time() - start_time

    report = {

        "architecture": ARCHITECTURE,

        "model_id": MODEL_ID,

        "model_revision": MODEL_REVISION,

        "backbone_frozen": True,

        "feature_cache": True,

        "trainable_parameters": trainable_params,

        "epochs_completed": len(history),

        "best_epoch": best_epoch,

        "best_validation_metrics": best_metrics,

        "total_training_seconds": total_seconds,

        "cache_metadata": cache_metadata,

        "config": vars(args),

        "test_evaluated": False,
    }

    save_json(

        result_dir / "training_report.json",

        report,
    )

    print()
    print("=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)

    print("Epochs completed:", len(history))

    print("Best epoch:", best_epoch)

    print(
        f"Best Val Accuracy: "
        f"{best_metrics['accuracy']*100:.2f}%"
    )

    print(f"Best Val Macro F1: {best_f1:.4f}")

    print(
        f"Best Val False Normal Rate: "
        f"{best_metrics['false_normal_rate']*100:.2f}%"
    )

    print(f"Training time: {total_seconds/60:.2f} minutes")

    print()

    print("Best checkpoint:", checkpoint_dir / "best.pt")

    print("History:", result_dir / "history.json")

    print("Report:", result_dir / "training_report.json")

    print()

    print("Final status: PASS")


if __name__ == "__main__":

    main()
