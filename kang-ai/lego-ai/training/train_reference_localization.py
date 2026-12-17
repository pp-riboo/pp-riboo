
import argparse
import json
import math
import time

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import (
    CLASSES,
    CLASS_TO_IDX,
    load_class_weights,
)

from reference_dataset import (
    MODEL_ID,
    MODEL_REVISION,
    PATCH_COUNT,
    HIDDEN_SIZE,
)

from localization_dataset import (
    create_localization_dataloader,
)

from train_reference_local import (
    ReferenceLocalMatchingClassifier,
    save_json,
)

from train_resnet18 import (
    set_seed,
    get_device,
    calculate_metrics,
)

from diagnose_reference_features import (
    localization_auc,
)


ROOT = Path(__file__).resolve().parents[1]

ARCHITECTURE = "dinov3_reference_localization_r2"
SEED = 42


# ==================================================
# 1. Arguments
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

    parser.add_argument("--loc-weight", type=float, default=1.0)

    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--run-name", required=True)

    return parser.parse_args()


# ==================================================
# 2. Classification + Localization Model
# ==================================================

class ReferenceLocalizationClassifier(
    ReferenceLocalMatchingClassifier
):

    def __init__(self, top_k=32, dropout=0.2):

        super().__init__(
            top_k=top_k,
            dropout=dropout,
        )

        # Direct 32 + Query Matching 32
        self.localization_head = nn.Sequential(

            nn.Linear(64, 32),

            nn.GELU(),

            nn.Linear(32, 1),
        )

    def forward(self, features):

        assert features.shape[1:] == (
            2,
            PATCH_COUNT,
            HIDDEN_SIZE,
        )

        # ------------------------------------------
        # Fixed Feature Matching
        # ------------------------------------------

        with torch.no_grad():

            query = F.normalize(
                features[:, 0].float(),
                dim=-1,
            )

            reference = F.normalize(
                features[:, 1].float(),
                dim=-1,
            )

            direct_diff = (
                query - reference
            ).abs()

            similarity = torch.bmm(
                query,
                reference.transpose(1, 2),
            )

            similarity.masked_fill_(
                ~self.local_mask,
                float("-inf"),
            )

            q_to_r = similarity.argmax(dim=2)

            r_to_q = similarity.argmax(dim=1)

            matched_reference = torch.gather(
                reference,
                dim=1,
                index=q_to_r.unsqueeze(-1).expand(
                    -1, -1, HIDDEN_SIZE
                ),
            )

            matched_query = torch.gather(
                query,
                dim=1,
                index=r_to_q.unsqueeze(-1).expand(
                    -1, -1, HIDDEN_SIZE
                ),
            )

            query_diff = (
                query - matched_reference
            ).abs()

            reference_diff = (
                reference - matched_query
            ).abs()

            scale = math.sqrt(HIDDEN_SIZE)

        # ------------------------------------------
        # Shared Trainable Patch Encoder
        # ------------------------------------------

        direct_encoded = self.patch_encoder(
            direct_diff * scale
        )

        query_encoded = self.patch_encoder(
            query_diff * scale
        )

        reference_encoded = self.patch_encoder(
            reference_diff * scale
        )

        # ------------------------------------------
        # Classification Head
        # ------------------------------------------

        pooled = torch.cat(
            [
                self.pool_features(direct_encoded),
                self.pool_features(query_encoded),
                self.pool_features(reference_encoded),
            ],
            dim=1,
        )

        class_logits = self.classifier(pooled)

        # ------------------------------------------
        # Localization Head
        # Query Coordinate System
        # ------------------------------------------

        localization_features = torch.cat(
            [
                direct_encoded,
                query_encoded,
            ],
            dim=-1,
        )

        mask_logits = self.localization_head(
            localization_features
        ).squeeze(-1)

        return class_logits, mask_logits


# ==================================================
# 3. Patch-balanced Localization Loss
# ==================================================

def localization_loss(logits, targets):

    logits = logits.float()
    targets = targets.float()

    losses = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none",
    )

    positive_count = targets.sum(dim=1)

    negative_count = (
        1 - targets
    ).sum(dim=1)

    positive_loss = (
        losses * targets
    ).sum(dim=1) / positive_count.clamp_min(1)

    negative_loss = (
        losses * (1 - targets)
    ).sum(dim=1) / negative_count.clamp_min(1)

    # 오류 이미지:
    # Positive / Negative Loss에 동일한 비중 부여
    #
    # 정상 이미지:
    # 모든 Patch가 Negative

    has_positive = positive_count > 0
    has_negative = negative_count > 0

    valid_groups = (
        has_positive.float()
        + has_negative.float()
    ).clamp_min(1)

    balanced = (
        positive_loss * has_positive
        + negative_loss * has_negative
    ) / valid_groups

    return balanced.mean()


# ==================================================
# 4. Training / Validation Epoch
# ==================================================

def run_localization_epoch(
    model,
    loader,
    criterion,
    device,
    amp_enabled,
    loc_weight,
    optimizer=None,
    scaler=None,
):

    training = optimizer is not None

    model.train(training)

    start = time.time()

    confusion = torch.zeros(
        (len(CLASSES), len(CLASSES)),
        dtype=torch.long,
    )

    total_samples = 0

    classification_sum = 0.0
    classification_weight = 0.0
    localization_sum = 0.0

    patch_tp = 0
    patch_fp = 0
    patch_fn = 0

    normal_images = 0
    normal_mask_alarms = 0

    error_ious = []
    localization_aucs = []

    for batch_index, batch in enumerate(loader):

        features, labels, targets, foregrounds = batch

        # 평가용 foreground는 GPU 입력으로 사용하지 않음
        features = features.to(
            device, non_blocking=True
        )

        labels = labels.to(
            device, non_blocking=True
        )

        targets = targets.to(
            device, non_blocking=True
        )

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            with torch.autocast(
                "cuda",
                dtype=torch.float16,
                enabled=amp_enabled,
            ):

                class_logits, mask_logits = model(
                    features
                )

                class_loss = criterion(
                    class_logits,
                    labels,
                )

            # BCE는 FP32로 계산
            loc_loss = localization_loss(
                mask_logits,
                targets,
            )

            loss = (
                class_loss
                + loc_weight * loc_loss
            )

            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite loss")

            if training:

                scaler.scale(loss).backward()

                scaler.step(optimizer)

                scaler.update()

        with torch.no_grad():

            batch_size = labels.shape[0]

            total_samples += batch_size

            batch_weight = (
                criterion.weight[labels].sum().item()
            )

            classification_sum += (
                class_loss.item() * batch_weight
            )

            classification_weight += batch_weight

            localization_sum += (
                loc_loss.item() * batch_size
            )

            # --------------------------------------
            # Classification metrics
            # --------------------------------------

            predictions = class_logits.argmax(dim=1)

            indices = (
                labels * len(CLASSES)
                + predictions
            )

            confusion += torch.bincount(
                indices,
                minlength=len(CLASSES) ** 2,
            ).reshape(
                len(CLASSES),
                len(CLASSES),
            ).cpu()

            # --------------------------------------
            # Localization metrics
            # sigmoid >= 0.5
            # --------------------------------------

            scores = mask_logits.detach().float()

            predicted_mask = scores >= 0

            true_mask = targets.bool()

            patch_tp += (
                predicted_mask & true_mask
            ).sum().item()

            patch_fp += (
                predicted_mask & ~true_mask
            ).sum().item()

            patch_fn += (
                ~predicted_mask & true_mask
            ).sum().item()

            normal = labels == 0

            normal_images += normal.sum().item()

            normal_mask_alarms += (
                normal & predicted_mask.any(dim=1)
            ).sum().item()

            # 오류 이미지의 IoU
            error = labels != 0

            intersection = (
                predicted_mask & true_mask
            ).sum(dim=1)

            union = (
                predicted_mask | true_mask
            ).sum(dim=1)

            iou = (
                intersection.float()
                / union.clamp_min(1)
            )

            error_ious.extend(
                iou[error].cpu().tolist()
            )

            # Validation Localization AUC
            # 기존 진단과 동일한 foreground 기준
            if not training:

                score_np = scores.cpu().numpy()

                target_np = (
                    true_mask.cpu().numpy()
                )

                foreground_np = (
                    foregrounds.numpy().astype(bool)
                )

                label_np = labels.cpu().numpy()

                for i in range(batch_size):

                    if label_np[i] == 0:
                        continue

                    auc = localization_auc(
                        score_np[i],
                        target_np[i],
                        foreground_np[i],
                    )

                    if auc is not None:
                        localization_aucs.append(auc)

        if (batch_index + 1) % 50 == 0:

            print(
                f"Batch {batch_index + 1}/{len(loader)} "
                f"loss={loss.item():.4f}"
            )

    # ----------------------------------------------
    # Epoch Metrics
    # ----------------------------------------------

    metrics = calculate_metrics(confusion)

    classification_avg = (
        classification_sum
        / max(classification_weight, 1e-12)
    )

    localization_avg = (
        localization_sum / total_samples
    )

    patch_precision = (
        patch_tp / max(patch_tp + patch_fp, 1)
    )

    patch_recall = (
        patch_tp / max(patch_tp + patch_fn, 1)
    )

    patch_f1 = (
        2 * patch_tp
        / max(2 * patch_tp + patch_fp + patch_fn, 1)
    )

    metrics.update({

        "loss": (
            classification_avg
            + loc_weight * localization_avg
        ),

        "classification_loss": classification_avg,

        "localization_loss": localization_avg,

        "false_positive_rate": (
            confusion[0, 1:].sum().item()
            / max(confusion[0].sum().item(), 1)
        ),

        "patch_precision": patch_precision,

        "patch_recall": patch_recall,

        "patch_f1": patch_f1,

        "error_mean_iou": (
            float(np.mean(error_ious))
            if error_ious else None
        ),

        "localization_auc": (
            float(np.mean(localization_aucs))
            if localization_aucs else None
        ),

        "valid_localization_auc_images": (
            len(localization_aucs)
        ),

        "normal_mask_alarm_rate": (
            normal_mask_alarms
            / max(normal_images, 1)
        ),

        "samples": total_samples,

        "elapsed_seconds": time.time() - start,
    })

    return metrics


# ==================================================
# 5. Checkpoint
# ==================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    epoch,
    metrics,
    args,
    cache_metadata,
):

    checkpoint = {

        "architecture": ARCHITECTURE,

        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,

        "backbone_frozen": True,
        "feature_cache": True,

        "patch_count": PATCH_COUNT,
        "hidden_size": HIDDEN_SIZE,

        "local_radius": model.local_radius,

        "localization_weight": args.loc_weight,

        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": (
            optimizer.state_dict()
        ),

        "scheduler_state_dict": (
            scheduler.state_dict()
        ),

        "scaler_state_dict": scaler.state_dict(),

        "validation_metrics": metrics,

        "classes": list(CLASSES),

        "class_to_idx": CLASS_TO_IDX,

        "cache_metadata": cache_metadata,

        "seed": SEED,

        "config": vars(args),
    }

    temp = path.with_suffix(".tmp")

    torch.save(checkpoint, temp)

    temp.replace(path)


# ==================================================
# 6. Main
# ==================================================

def main():

    torch.set_num_threads(2)

    torch.set_num_interop_threads(1)

    args = parse_args()

    assert args.epochs > 0
    assert args.batch_size > 0
    assert args.workers >= 0
    assert args.patience > 0
    assert args.loc_weight >= 0
    assert args.lr > 0
    assert args.weight_decay >= 0
    assert 0 <= args.dropout < 1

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
            "Run name already exists."
        )

    # ----------------------------------------------
    # DataLoader
    # ----------------------------------------------

    train_loader = create_localization_dataloader(
        "train",
        batch_size=args.batch_size,
        num_workers=args.workers,
    )

    val_loader = create_localization_dataloader(
        "val",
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
    # Model
    # ----------------------------------------------

    model = ReferenceLocalizationClassifier(
        top_k=args.top_k,
        dropout=args.dropout,
    ).to(device)

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert trainable_params == 54181

    # Forward Smoke Test
    model.eval()

    features, labels, masks, foregrounds = (
        next(iter(val_loader))
    )

    with torch.inference_mode():

        class_logits, mask_logits = model(
            features.to(device)
        )

    assert class_logits.shape == (
        features.shape[0],
        len(CLASSES),
    )

    assert mask_logits.shape == (
        features.shape[0],
        PATCH_COUNT,
    )

    assert torch.isfinite(class_logits).all()

    assert torch.isfinite(mask_logits).all()

    print("Model forward test: PASS")

    print("Classification:", class_logits.shape)

    print("Localization:", mask_logits.shape)

    # ----------------------------------------------
    # Optimizer / Scheduler
    # ----------------------------------------------

    criterion = nn.CrossEntropyLoss(
        weight=load_class_weights(device)
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
            eta_min=1e-6,
        )
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp_enabled,
    )

    checkpoint_dir.mkdir(parents=True)

    result_dir.mkdir(parents=True)

    save_json(
        result_dir / "config.json",
        {
            **vars(args),
            "architecture": ARCHITECTURE,
            "trainable_parameters": trainable_params,
            "cache_metadata": cache_metadata,
        },
    )

    print()
    print("=" * 60)
    print("REFERENCE LOCALIZATION TRAINING")
    print("=" * 60)

    print("Trainable parameters:", trainable_params)

    print("Train images:", len(train_loader.dataset))

    print("Val images:", len(val_loader.dataset))

    print("Localization weight:", args.loc_weight)

    print("Batch size:", args.batch_size)

    print("CPU threads:", torch.get_num_threads())

    print("AMP:", amp_enabled)

    print("DINOv3 runtime inference: OFF")

    # ----------------------------------------------
    # Training Loop
    # ----------------------------------------------

    history = []

    best_f1 = -1.0

    best_epoch = 0

    best_metrics = None

    patience_counter = 0

    start = time.time()

    for epoch in range(1, args.epochs + 1):

        print()
        print("=" * 60)
        print(f"Epoch {epoch}/{args.epochs}")
        print("=" * 60)

        current_lr = optimizer.param_groups[0]["lr"]

        torch.cuda.reset_peak_memory_stats()

        train = run_localization_epoch(
            model,
            train_loader,
            criterion,
            device,
            amp_enabled,
            args.loc_weight,
            optimizer,
            scaler,
        )

        val = run_localization_epoch(
            model,
            val_loader,
            criterion,
            device,
            amp_enabled,
            args.loc_weight,
        )

        assert train["samples"] == 2820

        assert val["samples"] == 600

        peak_memory = (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )

        scheduler.step()

        history.append({

            "epoch": epoch,

            "learning_rate": current_lr,

            "train": train,

            "val": val,

            "peak_gpu_memory_mib": peak_memory,
        })

        print()
        print("EPOCH SUMMARY")

        print(
            f"Train Class Loss: "
            f"{train['classification_loss']:.4f}"
        )

        print(
            f"Train Loc Loss: "
            f"{train['localization_loss']:.4f}"
        )

        print(
            f"Train Macro F1: "
            f"{train['macro_f1']:.4f}"
        )

        print(
            f"Val Class Loss: "
            f"{val['classification_loss']:.4f}"
        )

        print(
            f"Val Loc Loss: "
            f"{val['localization_loss']:.4f}"
        )

        print(
            f"Val Accuracy: "
            f"{val['accuracy'] * 100:.2f}%"
        )

        print(
            f"Val Macro F1: "
            f"{val['macro_f1']:.4f}"
        )

        print(
            f"Val FNR: "
            f"{val['false_normal_rate'] * 100:.2f}%"
        )

        print(
            f"Val FPR: "
            f"{val['false_positive_rate'] * 100:.2f}%"
        )

        print(
            f"Val Patch F1: "
            f"{val['patch_f1']:.4f}"
        )

        print(
            f"Val Error IoU: "
            f"{val['error_mean_iou']:.4f}"
        )

        print(
            "Val Localization AUC:",
            val["localization_auc"],
        )

        print(
            f"Peak GPU Memory: "
            f"{peak_memory:.2f} MiB"
        )

        print(
            f"Epoch time: "
            f"{train['elapsed_seconds'] + val['elapsed_seconds']:.2f}s"
        )

        # 기존 실험과 동일하게 Macro F1 기준 저장
        if val["macro_f1"] > best_f1:

            best_f1 = val["macro_f1"]

            best_epoch = epoch

            best_metrics = val

            patience_counter = 0

            save_checkpoint(
                checkpoint_dir / "best.pt",
                model,
                optimizer,
                scheduler,
                scaler,
                epoch,
                val,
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

        save_checkpoint(
            checkpoint_dir / "last.pt",
            model,
            optimizer,
            scheduler,
            scaler,
            epoch,
            val,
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
    # Final Report
    # ----------------------------------------------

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

        "total_training_seconds": (
            time.time() - start
        ),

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

    print(json.dumps(best_metrics, indent=2))

    print("Best epoch:", best_epoch)

    print("Best checkpoint:", checkpoint_dir / "best.pt")

    print("Report:", result_dir / "training_report.json")

    print("Final status: PASS")


if __name__ == "__main__":

    main()
