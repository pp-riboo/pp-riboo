
import argparse
import json
import math
import time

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

ARCHITECTURE = "dinov3_reference_local_r2"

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

    return parser.parse_args()


# ==================================================
# 2. Reference-conditioned 모델
# ==================================================


class ReferenceLocalMatchingClassifier(nn.Module):

    def __init__(self, top_k=32, dropout=0.2):

        super().__init__()

        assert 1 <= top_k <= PATCH_COUNT

        self.top_k = top_k
        self.local_radius = 2

        # 공유 Patch Encoder
        self.patch_encoder = nn.Sequential(
            nn.Linear(HIDDEN_SIZE, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
        )

        # 3가지 비교 방식 × 64차원
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(192, len(CLASSES)),
        )

        # 32 × 32 Patch Grid
        grid_size = math.isqrt(PATCH_COUNT)

        assert grid_size ** 2 == PATCH_COUNT

        indices = torch.arange(PATCH_COUNT)

        rows = indices // grid_size
        cols = indices % grid_size

        row_distance = (
            rows[:, None] - rows[None, :]
        ).abs()

        col_distance = (
            cols[:, None] - cols[None, :]
        ).abs()

        # 각 Patch 주변 5 × 5 탐색 영역
        local_mask = (
            (row_distance <= self.local_radius)
            &
            (col_distance <= self.local_radius)
        )

        self.register_buffer(
            "local_mask",
            local_mask,
            persistent=False,
        )

    def pool_features(self, features):

        # 전체 평균
        mean_features = features.mean(dim=1)

        # 상위 K개 Patch 평균
        top_features = torch.topk(
            features,
            k=self.top_k,
            dim=1,
            largest=True,
            sorted=False,
        ).values.mean(dim=1)

        return torch.cat(
            [mean_features, top_features],
            dim=1,
        )

    def forward(self, features):

        assert features.ndim == 4

        assert features.shape[1:] == (
            2,
            PATCH_COUNT,
            HIDDEN_SIZE,
        )

        # Backbone 특징과 Matching은 고정
        with torch.no_grad():

            query = F.normalize(
                features[:, 0].float(),
                p=2,
                dim=-1,
            )

            reference = F.normalize(
                features[:, 1].float(),
                p=2,
                dim=-1,
            )

            # ======================================
            # 1. 기존 동일 위치 비교
            # ======================================

            direct_diff = torch.abs(
                query - reference
            )

            # ======================================
            # 2. Patch별 Cosine Similarity
            # ======================================

            # [B, 1024, 1024]
            similarity = torch.bmm(
                query,
                reference.transpose(1, 2),
            )

            # 주변 Patch 이외의 후보 제거
            similarity.masked_fill_(
                ~self.local_mask,
                float("-inf"),
            )

            # ======================================
            # 3. Query -> Reference
            # ======================================

            q_to_r = similarity.argmax(dim=2)

            matched_reference = torch.gather(
                reference,
                dim=1,
                index=q_to_r.unsqueeze(-1).expand(
                    -1, -1, HIDDEN_SIZE
                ),
            )

            query_diff = torch.abs(
                query - matched_reference
            )

            # ======================================
            # 4. Reference -> Query
            # ======================================

            r_to_q = similarity.argmax(dim=1)

            matched_query = torch.gather(
                query,
                dim=1,
                index=r_to_q.unsqueeze(-1).expand(
                    -1, -1, HIDDEN_SIZE
                ),
            )

            reference_diff = torch.abs(
                reference - matched_query
            )

            scale = math.sqrt(HIDDEN_SIZE)

        # ==========================================
        # 5. 공유 Patch Encoder
        # ==========================================

        direct_encoded = self.patch_encoder(
            direct_diff * scale
        )

        query_encoded = self.patch_encoder(
            query_diff * scale
        )

        reference_encoded = self.patch_encoder(
            reference_diff * scale
        )

        # ==========================================
        # 6. Pooling
        # ==========================================

        direct_pooled = self.pool_features(
            direct_encoded
        )

        query_pooled = self.pool_features(
            query_encoded
        )

        reference_pooled = self.pool_features(
            reference_encoded
        )

        # 64 + 64 + 64 = 192
        combined = torch.cat(
            [
                direct_pooled,
                query_pooled,
                reference_pooled,
            ],
            dim=1,
        )

        # 192 -> 4
        return self.classifier(combined)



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

        "feature_type": "direct_bidirectional_local_r2",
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

    train_loader = create_reference_dataloader(

        split="train",

        batch_size=args.batch_size,

        num_workers=args.workers,
    )

    val_loader = create_reference_dataloader(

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

    model = ReferenceLocalMatchingClassifier(
    top_k=args.top_k,
    dropout=args.dropout,
    ).to(device)

    trainable_params = sum(

        p.numel()

        for p in model.parameters()

        if p.requires_grad
    )

    assert trainable_params == 52068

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
    print("REFERENCE DIFFERENCE TRAINING")
    print("=" * 60)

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
