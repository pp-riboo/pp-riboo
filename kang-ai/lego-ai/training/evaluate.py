
import json
import argparse
from pathlib import Path

import torch
import torch.nn as nn

from torchvision.models import resnet18

from dataset import (
    create_dataloader,
    load_class_weights,
    CLASSES,
    CLASS_TO_IDX,
)

from train_resnet18 import (
    run_epoch,
    get_device,
)


ROOT = Path(__file__).resolve().parents[1]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-name",
        default="baseline_v2"
    )

    args = parser.parse_args()

    device = get_device()

    checkpoint_path = (
        ROOT / "checkpoints" / "resnet18"
        / args.run_name / "best.pt"
    )

    report_path = (
        ROOT / "results" / "resnet18"
        / args.run_name / "test_report.json"
    )

    if report_path.exists():
        raise FileExistsError(
            "Test report already exists"
        )

    # Best checkpoint 불러오기
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["class_to_idx"] == CLASS_TO_IDX

    model = resnet18(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        len(CLASSES),
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    # Test 데이터셋
    loader = create_dataloader(
        split="test",
        batch_size=32,
        num_workers=2,
    )

    criterion = nn.CrossEntropyLoss(
        weight=load_class_weights(device)
    )

    print("=" * 60)
    print("RESNET-18 TEST EVALUATION")
    print("=" * 60)

    print("Checkpoint:", checkpoint_path)
    print("Best epoch:", checkpoint["epoch"])
    print("Test images:", len(loader.dataset))

    # 기존 평가 함수 재사용
    with torch.inference_mode():

        metrics = run_epoch(
            model=model,
            loader=loader,
            criterion=criterion,
            device=device,
            amp_enabled=not checkpoint["config"]["no_amp"],
        )

    assert metrics["samples"] == 604

    report = {
        "architecture": "resnet18",
        "run_name": args.run_name,
        "checkpoint_epoch": checkpoint["epoch"],
        "validation_metrics": checkpoint["validation_metrics"],
        "test_metrics": metrics,
    }

    with open(report_path, "w") as f:

        json.dump(
            report,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print("TEST RESULTS")
    print("-" * 60)

    print(f"Loss            : {metrics['loss']:.4f}")
    print(f"Accuracy        : {metrics['accuracy']*100:.2f}%")
    print(f"Macro Precision : {metrics['macro_precision']:.4f}")
    print(f"Macro Recall    : {metrics['macro_recall']:.4f}")
    print(f"Macro F1        : {metrics['macro_f1']:.4f}")
    print(f"False Normal    : {metrics['false_normal_rate']*100:.2f}%")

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
