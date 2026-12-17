
import os
import json
import time
import random
import argparse
from pathlib import Path

import numpy as np

import torch
import torch.nn as nn

from torchvision.models import resnet18, ResNet18_Weights

from dataset import (
    create_dataloader,
    load_class_weights,
    CLASSES,
    CLASS_TO_IDX,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


# ==================================================
# 1. 기본 설정
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

SEED = 42
NUM_CLASSES = len(CLASSES)


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)

    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--run-name", type=str, required=True)

    parser.add_argument("--no-amp", action="store_true")

    return parser.parse_args()


# ==================================================
# 2. Random Seed 설정
# ==================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==================================================
# 3. GPU 환경 확인
# ==================================================

def get_device():

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":

        raise RuntimeError(
            "Run source scripts/setup_gpu.sh first"
        )

    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":

        raise RuntimeError("Invalid CUDA device order")

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA unavailable")

    if torch.cuda.device_count() != 1:

        raise RuntimeError("Invalid visible GPU count")

    return torch.device("cuda:0")


# ==================================================
# 4. ResNet-18 모델 생성
# ==================================================

def build_model(device):

    weights = ResNet18_Weights.IMAGENET1K_V1

    model = resnet18(weights=weights)

    # 기존 ImageNet 1000개 클래스 출력 제거
    # LEGO 오류 분류 4개 클래스로 변경
    model.fc = nn.Linear(
        model.fc.in_features,
        NUM_CLASSES,
    )

    return model.to(device)


# ==================================================
# 5. 평가 지표 계산
# ==================================================

def calculate_metrics(confusion):

    confusion = confusion.to(torch.float64)

    true_positive = confusion.diag()

    actual = confusion.sum(dim=1)
    predicted = confusion.sum(dim=0)

    precision = (
        true_positive / predicted.clamp(min=1)
    )

    recall = (
        true_positive / actual.clamp(min=1)
    )

    f1 = (
        2 * precision * recall
        / (precision + recall).clamp(min=1e-12)
    )

    accuracy = (
        true_positive.sum()
        / confusion.sum().clamp(min=1)
    )

    # 오류 이미지를 정상으로 잘못 판단한 비율
    error_count = confusion[1:, :].sum()

    false_normal_count = confusion[1:, 0].sum()

    false_normal_rate = (
        false_normal_count / error_count.clamp(min=1)
    )

    return {
        "accuracy": accuracy.item(),

        "macro_precision": precision.mean().item(),
        "macro_recall": recall.mean().item(),
        "macro_f1": f1.mean().item(),

        "false_normal_rate": false_normal_rate.item(),

        "false_normal_count": int(
            false_normal_count.item()
        ),

        "error_count": int(error_count.item()),

        "class_precision": {
            name: precision[i].item()
            for i, name in enumerate(CLASSES)
        },

        "class_recall": {
            name: recall[i].item()
            for i, name in enumerate(CLASSES)
        },

        "class_f1": {
            name: f1[i].item()
            for i, name in enumerate(CLASSES)
        },

        "confusion_matrix": (
            confusion.to(torch.int64).tolist()
        ),
    }


# ==================================================
# 6. Epoch 단위 학습 및 검증
# ==================================================

def run_epoch(
    model,
    loader,
    criterion,
    device,
    amp_enabled,
    optimizer=None,
    scaler=None,
):

    training = optimizer is not None

    model.train(training)

    confusion = torch.zeros(
        NUM_CLASSES,
        NUM_CLASSES,
        dtype=torch.int64,
    )

    total_loss = 0.0
    total_weight = 0.0

    start_time = time.time()

    for batch_index, (images, labels) in enumerate(
        loader, start=1
    ):

        images = images.to(
            device, non_blocking=True
        )

        labels = labels.to(
            device, non_blocking=True
        )

        if training:

            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=amp_enabled,
            ):

                outputs = model(images)

                loss = criterion(outputs, labels)

            if not torch.isfinite(loss).item():

                raise RuntimeError(
                    f"Non-finite loss at batch {batch_index}"
                )

            if training:

                scaler.scale(loss).backward()

                scaler.step(optimizer)
                scaler.update()

        # Weighted Cross Entropy의 정확한 Epoch 평균
        batch_weight = (
            criterion.weight[labels].sum().item()
        )

        total_loss += loss.item() * batch_weight
        total_weight += batch_weight

        # Confusion Matrix 업데이트
        predictions = outputs.detach().argmax(dim=1)

        indices = (
            labels.detach() * NUM_CLASSES
            + predictions
        ).cpu()

        batch_confusion = torch.bincount(
            indices,
            minlength=NUM_CLASSES ** 2,
        ).reshape(NUM_CLASSES, NUM_CLASSES)

        confusion += batch_confusion

        if training and (
            batch_index % 20 == 0
            or batch_index == len(loader)
        ):

            running_accuracy = (
                confusion.diag().sum().item()
                / confusion.sum().item()
            )

            print(
                f"  Batch {batch_index:03d}/{len(loader):03d}"
                f" | Loss: {total_loss / total_weight:.4f}"
                f" | Acc: {running_accuracy * 100:.2f}%",
                flush=True,
            )

    metrics = calculate_metrics(confusion)

    metrics["loss"] = total_loss / total_weight

    metrics["elapsed_seconds"] = (
        time.time() - start_time
    )

    metrics["samples"] = int(
        confusion.sum().item()
    )

    return metrics


# ==================================================
# 7. Checkpoint 저장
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
        "architecture": "resnet18",

        "pretrained_weights": "IMAGENET1K_V1",

        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": (
            optimizer.state_dict()
        ),

        "scheduler_state_dict": (
            scheduler.state_dict()
        ),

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

    # 저장 중 문제가 발생하더라도
    # 기존 Checkpoint가 손상되지 않도록 처리
    temporary = path.with_suffix(".tmp")

    torch.save(checkpoint, temporary)

    temporary.replace(path)


def save_json(path, data):

    with open(path, "w", encoding="utf-8") as f:

        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
        )


# ==================================================
# 8. 메인 학습 함수
# ==================================================

def main():

    args = parse_args()

    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.workers < 0
        or args.patience < 1
        or args.lr <= 0
    ):

        raise ValueError("Invalid training configuration")

    set_seed(SEED)

    device = get_device()

    amp_enabled = not args.no_amp

    checkpoint_dir = (
        ROOT / "checkpoints" / "resnet18"
        / args.run_name
    )

    result_dir = (
        ROOT / "results" / "resnet18"
        / args.run_name
    )

    # 이전 실험 덮어쓰기 방지
    if checkpoint_dir.exists() or result_dir.exists():

        raise FileExistsError(
            "Run name already exists. "
            "Use a different --run-name."
        )

    print("=" * 60)
    print("LEGO RESNET-18 BASELINE TRAINING")
    print("=" * 60)

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("AMP:", amp_enabled)

    print("Epochs:", args.epochs)
    print("Batch size:", args.batch_size)
    print("Learning rate:", args.lr)
    print("Run name:", args.run_name)

    # ----------------------------------------------
    # DataLoader 생성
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

    print("Train images:", len(train_loader.dataset))
    print("Val images:", len(val_loader.dataset))

    # ----------------------------------------------
    # 모델 생성
    # ----------------------------------------------

    print("\nLoading ImageNet pretrained weights...")

    model = build_model(device)

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", trainable_parameters)

    # ----------------------------------------------
    # Loss 및 Optimizer
    # ----------------------------------------------

    class_weights = load_class_weights(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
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

    checkpoint_dir.mkdir(
        parents=True, exist_ok=False
    )

    result_dir.mkdir(
        parents=True, exist_ok=False
    )

    save_json(
        result_dir / "config.json",
        vars(args),
    )

    # ----------------------------------------------
    # 학습 시작
    # ----------------------------------------------

    history = []

    best_f1 = -1.0
    best_epoch = 0
    best_metrics = None

    no_improvement = 0

    training_start = time.time()

    for epoch in range(1, args.epochs + 1):

        print()
        print("=" * 60)
        print(f"EPOCH {epoch:02d}/{args.epochs:02d}")
        print("=" * 60)

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Learning rate: {current_lr:.8f}")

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
            torch.cuda.max_memory_allocated() / 1024**2
        )

        scheduler.step()

        epoch_result = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "train": train_metrics,
            "val": val_metrics,
            "peak_gpu_memory_mib": peak_memory,
        }

        history.append(epoch_result)

        print()
        print(
            f"Train Loss : {train_metrics['loss']:.4f}"
            f" | Acc: {train_metrics['accuracy'] * 100:.2f}%"
            f" | F1: {train_metrics['macro_f1']:.4f}"
        )

        print(
            f"Val Loss   : {val_metrics['loss']:.4f}"
            f" | Acc: {val_metrics['accuracy'] * 100:.2f}%"
            f" | F1: {val_metrics['macro_f1']:.4f}"
        )

        print(
            "False Normal Rate:",
            f"{val_metrics['false_normal_rate'] * 100:.2f}%"
        )

        print(f"Peak GPU memory: {peak_memory:.2f} MiB")

        print("\nValidation class F1:")

        for name in CLASSES:

            print(
                f"  {name:20s}: "
                f"{val_metrics['class_f1'][name]:.4f}"
            )

        # ------------------------------------------
        # Best Model 저장
        # ------------------------------------------

        current_f1 = val_metrics["macro_f1"]

        if current_f1 > best_f1:

            best_f1 = current_f1
            best_epoch = epoch
            best_metrics = val_metrics

            no_improvement = 0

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

            print("\nBest model saved")

        else:

            no_improvement += 1

        # 가장 최근 모델도 저장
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

        print(
            f"Early stopping counter: "
            f"{no_improvement}/{args.patience}"
        )

        # ------------------------------------------
        # Early Stopping
        # ------------------------------------------

        if no_improvement >= args.patience:

            print("\nEarly stopping triggered")

            break

    # ----------------------------------------------
    # 최종 학습 결과
    # ----------------------------------------------

    elapsed = time.time() - training_start

    report = {
        "architecture": "resnet18",

        "epochs_completed": len(history),

        "best_epoch": best_epoch,

        "best_validation_metrics": best_metrics,

        "total_training_seconds": elapsed,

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
        "Best Val Accuracy:",
        f"{best_metrics['accuracy'] * 100:.2f}%"
    )

    print(
        "Best Val Macro F1:",
        f"{best_f1:.4f}"
    )

    print(
        "Best Val False Normal Rate:",
        f"{best_metrics['false_normal_rate'] * 100:.2f}%"
    )

    print(
        "Training time:",
        f"{elapsed / 60:.2f} minutes"
    )

    print("\nBest checkpoint:", checkpoint_dir / "best.pt")
    print("History:", result_dir / "history.json")
    print("Report:", result_dir / "training_report.json")

    print("\nFinal status: PASS")


if __name__ == "__main__":

    main()
