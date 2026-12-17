
import os

os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from dataset import (
    create_dataloader,
    load_class_weights,
    CLASSES,
    CLASS_TO_IDX,
)

from train_resnet18 import (
    get_device,
    run_epoch,
)

from train_dinov3 import (
    DinoV3Classifier,
    MODEL_ID,
    save_json,
)


ROOT = Path(__file__).resolve().parents[1]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-name",
        required=True,
    )

    args = parser.parse_args()

    device = get_device()

    checkpoint_path = (
        ROOT / "checkpoints" / "dinov3"
        / args.run_name / "best.pt"
    )

    report_path = (
        ROOT / "results" / "dinov3"
        / args.run_name / "test_report.json"
    )

    if report_path.exists():
        raise FileExistsError(
            "Test report already exists"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["architecture"] == "dinov3_vitb16"
    assert checkpoint["class_to_idx"] == CLASS_TO_IDX
    assert checkpoint["model_id"] == MODEL_ID
    assert checkpoint["backbone_frozen"]
    assert checkpoint["feature_dim"] == 1536

    # 로컬 캐시에서 Backbone 불러오기
    model = DinoV3Classifier()

    # 학습 당시 Backbone 버전 확인
    assert (
        model.revision == checkpoint["model_revision"]
    ), "Backbone revision mismatch"

    # 학습된 분류기 복원
    model.classifier.load_state_dict(
        checkpoint["classifier_state_dict"]
    )

    model = model.to(device)
    model.eval()

    loader = create_dataloader(
        split="test",
        batch_size=checkpoint["config"]["batch_size"],
        num_workers=2,
    )

    criterion = nn.CrossEntropyLoss(
        weight=load_class_weights(device)
    )

    print("=" * 60)
    print("DINOV3 TEST EVALUATION")
    print("=" * 60)

    print("Model:", MODEL_ID)
    print("Checkpoint:", checkpoint_path)
    print("Best epoch:", checkpoint["epoch"])
    print("Test images:", len(loader.dataset))

    torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode():

        metrics = run_epoch(
            model=model,
            loader=loader,
            criterion=criterion,
            device=device,
            amp_enabled=not checkpoint["config"]["no_amp"],
        )

    assert metrics["samples"] == 604

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / 1024**2
    )

    report = {
        "architecture": "dinov3_vitb16",
        "model_id": MODEL_ID,
        "model_revision": model.revision,
        "run_name": args.run_name,
        "checkpoint_epoch": checkpoint["epoch"],
        "backbone_frozen": True,
        "validation_metrics": (
            checkpoint["validation_metrics"]
        ),
        "test_metrics": metrics,
        "peak_gpu_memory_mib": peak_memory,
    }

    save_json(report_path, report)

    print()
    print("TEST RESULTS")
    print("-" * 60)

    print(f"Loss            : {metrics['loss']:.4f}")
    print(f"Accuracy        : {metrics['accuracy']*100:.2f}%")
    print(f"Macro Precision : {metrics['macro_precision']:.4f}")
    print(f"Macro Recall    : {metrics['macro_recall']:.4f}")
    print(f"Macro F1        : {metrics['macro_f1']:.4f}")
    print(f"False Normal    : {metrics['false_normal_rate']*100:.2f}%")
    print(f"Peak GPU Memory : {peak_memory:.2f} MiB")

    print()
    print("CLASS METRICS")
    print("-" * 60)

    for name in CLASSES:

        p = metrics["class_precision"][name]
        r = metrics["class_recall"][name]
        f1 = metrics["class_f1"][name]

        print(
            f"{name:20s} "
            f"P: {p:.4f} "
            f"R: {r:.4f} "
            f"F1: {f1:.4f}"
        )

    print()
    print("CONFUSION MATRIX")
    print("-" * 60)

    for row in metrics["confusion_matrix"]:
        print(row)

    print()
    print("Report:", report_path)
    print("Final status: PASS")


if __name__ == "__main__":
    main()
