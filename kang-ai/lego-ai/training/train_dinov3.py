
import os

os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from transformers import AutoModel

from dataset import (
    create_dataloader,
    load_class_weights,
    CLASSES,
    CLASS_TO_IDX,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)

from train_resnet18 import (
    set_seed,
    get_device,
    run_epoch,
)


ROOT = Path(__file__).resolve().parents[1]

MODEL_ID = "facebook/dinov3-vitb16-pretrain-lvd1689m"

SEED = 42


# ==================================================
# 1. 하이퍼파라미터
# ==================================================

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--no-amp", action="store_true")

    return parser.parse_args()


# ==================================================
# 2. DINOv3 모델
# ==================================================

class DinoV3Classifier(nn.Module):

    def __init__(self):

        super().__init__()

        # 다운로드한 로컬 캐시 사용
        self.backbone = AutoModel.from_pretrained(
            MODEL_ID,
            local_files_only=True,
        )

        # Backbone 동결
        self.backbone.requires_grad_(False)
        self.backbone.eval()

        self.hidden_size = self.backbone.config.hidden_size

        self.num_register_tokens = (
            self.backbone.config.num_register_tokens
        )

        self.revision = getattr(
            self.backbone.config,
            "_commit_hash",
            None,
        )

        assert self.hidden_size == 768
        assert self.backbone.config.patch_size == 16
        assert self.num_register_tokens == 4

        # CLS 768 + Mean Patch 768
        self.classifier = nn.Linear(
            self.hidden_size * 2,
            len(CLASSES),
        )

    def train(self, mode=True):

        super().train(mode)

        # 학습 중에도 Backbone은 항상 평가 모드
        self.backbone.eval()

        return self

    def forward(self, images):

        # Backbone 역전파 비활성화
        with torch.no_grad():

            outputs = self.backbone(
                pixel_values=images
            )

            tokens = outputs.last_hidden_state

            # CLS Token
            cls_token = tokens[:, 0, :]

            # CLS와 Register Token 제외
            patch_tokens = tokens[
                :, 1 + self.num_register_tokens:, :
            ]

            # 512 / 16 = 32
            # 32 * 32 = 1024
            assert patch_tokens.shape[1] == 1024

            # Patch Feature 평균
            mean_patch = patch_tokens.float().mean(dim=1)

            # 768 + 768 = 1536
            features = torch.cat(
                [
                    cls_token.float(),
                    mean_patch,
                ],
                dim=1,
            )

        # 분류기만 학습
        logits = self.classifier(features)

        return logits


# ==================================================
# 3. 체크포인트 저장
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
):

    checkpoint = {
        "architecture": "dinov3_vitb16",
        "model_id": MODEL_ID,
        "model_revision": model.revision,
        "backbone_frozen": True,
        "feature_type": "cls_mean_patch",
        "feature_dim": 1536,

        "epoch": epoch,

        # 학습된 분류기만 저장
        "classifier_state_dict": (
            model.classifier.state_dict()
        ),

        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),

        "validation_metrics": val_metrics,

        "classes": list(CLASSES),
        "class_to_idx": CLASS_TO_IDX,

        "image_size": IMAGE_SIZE,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,

        "seed": SEED,
        "config": vars(args),
    }

    temp_path = path.with_suffix(".tmp")

    torch.save(checkpoint, temp_path)

    temp_path.replace(path)


# ==================================================
# 4. JSON 저장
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
# 5. 메인 학습 함수
# ==================================================

def main():

    args = parse_args()

    set_seed(SEED)

    device = get_device()

    amp_enabled = not args.no_amp

    checkpoint_dir = (
        ROOT / "checkpoints" / "dinov3"
        / args.run_name
    )

    result_dir = (
        ROOT / "results" / "dinov3"
        / args.run_name
    )

    # 기존 실험 덮어쓰기 방지
    if checkpoint_dir.exists() or result_dir.exists():

        raise FileExistsError(
            "Run name already exists. "
            "Use a different --run-name."
        )

    # ----------------------------------------------
    # Dataset / DataLoader
    # ----------------------------------------------

    train_loader = create_dataloader(
        split="train",
        batch_size=args.batch_size,
        num_workers=args.workers,
    )

    val_loader = create_dataloader(
        split="val",
        batch_size=args.batch_size,
        num_workers=args.workers,
    )

    # ----------------------------------------------
    # 모델 초기화
    # ----------------------------------------------

    print("Loading DINOv3...")

    model = DinoV3Classifier().to(device)

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert trainable_params == 6148

    assert all(
        not p.requires_grad
        for p in model.backbone.parameters()
    )

    # ----------------------------------------------
    # Loss / Optimizer
    # ----------------------------------------------

    class_weights = load_class_weights(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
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
    # 결과 디렉터리 생성
    # ----------------------------------------------

    checkpoint_dir.mkdir(parents=True)

    result_dir.mkdir(parents=True)

    save_json(
        result_dir / "config.json",
        {
            **vars(args),
            "model_id": MODEL_ID,
            "model_revision": model.revision,
            "backbone_frozen": True,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
        },
    )

    print("=" * 60)
    print("DINOV3 TRAINING")
    print("=" * 60)

    print("Model:", MODEL_ID)
    print("Device:", device)
    print("Image size:", IMAGE_SIZE)
    print("Total parameters:", total_params)
    print("Trainable parameters:", trainable_params)
    print("Train images:", len(train_loader.dataset))
    print("Val images:", len(val_loader.dataset))
    print("Batch size:", args.batch_size)
    print("Epochs:", args.epochs)
    print("AMP:", amp_enabled)
    print("Backbone frozen:", True)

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

        # Backbone에 Gradient가 없는지 확인
        assert all(
            p.grad is None
            for p in model.backbone.parameters()
        )

        assert not model.backbone.training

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
            f"Train Acc : "
            f"{train_metrics['accuracy'] * 100:.2f}%"
        )

        print(
            f"Train F1  : "
            f"{train_metrics['macro_f1']:.4f}"
        )

        print(f"Val Loss  : {val_metrics['loss']:.4f}")

        print(
            f"Val Acc   : "
            f"{val_metrics['accuracy'] * 100:.2f}%"
        )

        print(
            f"Val F1    : "
            f"{val_metrics['macro_f1']:.4f}"
        )

        print(
            f"False Normal Rate: "
            f"{val_metrics['false_normal_rate'] * 100:.2f}%"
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
        # Best Checkpoint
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
            )

            print("Best checkpoint updated")

        else:

            patience_counter += 1

            print(
                f"No improvement: "
                f"{patience_counter}/{args.patience}"
            )

        # Last Checkpoint
        save_checkpoint(
            checkpoint_dir / "last.pt",
            model,
            optimizer,
            scheduler,
            scaler,
            epoch,
            val_metrics,
            args,
        )

        save_json(
            result_dir / "history.json",
            history,
        )

        if patience_counter >= args.patience:

            print("Early stopping triggered")

            break

    # ----------------------------------------------
    # 최종 학습 결과 저장
    # ----------------------------------------------

    total_seconds = time.time() - start_time

    report = {
        "architecture": "dinov3_vitb16",
        "model_id": MODEL_ID,
        "model_revision": model.revision,

        "backbone_frozen": True,

        "total_parameters": total_params,
        "trainable_parameters": trainable_params,

        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_metrics": best_metrics,

        "total_training_seconds": total_seconds,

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
        f"{best_metrics['accuracy'] * 100:.2f}%"
    )

    print(f"Best Val Macro F1: {best_f1:.4f}")

    print(
        f"Best Val False Normal Rate: "
        f"{best_metrics['false_normal_rate'] * 100:.2f}%"
    )

    print(f"Training time: {total_seconds / 60:.2f} minutes")

    print()
    print("Best checkpoint:", checkpoint_dir / "best.pt")
    print("History:", result_dir / "history.json")
    print("Report:", result_dir / "training_report.json")

    print()
    print("Final status: PASS")


if __name__ == "__main__":

    main()
