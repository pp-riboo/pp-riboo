
import subprocess
import json
import shutil

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ERROR_DIR = ROOT / "models" / "errors_v4" / "truck"

OUTPUT_DIR = ROOT / "dataset" / "train_v2"

RENDER_SCRIPT = (
    ROOT / "scripts" / "render_dataset_v2_train.py"
)

BLENDERPROC = shutil.which("blenderproc")

if BLENDERPROC is None:
    raise RuntimeError("BlenderProc 실행 경로를 찾을 수 없습니다.")

VIEWS = 20
RESOLUTION = 512
SAMPLES = 32

labels = sorted(
    ERROR_DIR.glob("step_*/*/label.json")
)

if len(labels) != 115:
    raise RuntimeError(
        f"오류 모델 개수 불일치: {len(labels)}"
    )

required_files = [
    "rgb.png",
    "instance_mask.png",
    "instance_visual.png",
    "object_mask.png",
    "target_mask.png",
    "annotation.json"
]

results = []

print("전체 오류 모델:", len(labels))
print("목표 이미지 수:", len(labels) * VIEWS * 2)

for index, label_path in enumerate(labels):

    label = json.loads(
        label_path.read_text()
    )

    step = int(label["target_step"])
    case = label_path.parent.name

    # 모델마다 다른 촬영 조건 사용
    # 정상·오류 쌍은 동일한 seed 사용
    seed = 10000 + index

    step_name = f"step_{step:03d}"

    case_dir = (
        OUTPUT_DIR / step_name / case
    )

    print(
        f"\n[{index + 1}/{len(labels)}] "
        f"{step_name}/{case}",
        flush=True
    )

    for variant in ["normal", "error"]:

        variant_dir = case_dir / variant

        complete = all(
            (
                variant_dir
                / f"view_{view:04d}"
                / filename
            ).is_file()
            for view in range(VIEWS)
            for filename in required_files
        )

        if complete:

            # 기존 결과가 동일한 설정인지 확인
            try:
                for view in range(VIEWS):

                    annotation = json.loads(
                        (
                            variant_dir
                            / f"view_{view:04d}"
                            / "annotation.json"
                        ).read_text()
                    )

                    if (
                        annotation["environment"]["seed"] != seed
                        or annotation["environment"]["render_samples"] != SAMPLES
                        or annotation["resolution"] != [RESOLUTION, RESOLUTION]
                        or annotation["variant"] != variant
                        or annotation["target_step"] != step
                    ):
                        complete = False
                        break

            except Exception:
                complete = False

        if complete:
            print(f"[SKIP] {variant}")
            continue

        command = [
            BLENDERPROC,
            "run",
            str(RENDER_SCRIPT),
            "--step", str(step),
            "--error", case,
            "--variant", variant,
            "--views", str(VIEWS),
            "--resolution", str(RESOLUTION),
            "--samples", str(SAMPLES),
            "--seed", str(seed)
        ]

        subprocess.run(
            command,
            cwd=ROOT,
            check=True
        )

        for view in range(VIEWS):

            for filename in required_files:

                path = (
                    variant_dir
                    / f"view_{view:04d}"
                    / filename
                )

                if not path.is_file():
                    raise RuntimeError(
                        f"생성 파일 누락: {path}"
                    )

    results.append({
        "step": step,
        "case": case,
        "error_type": label["error_type"],
        "seed": seed,
        "views": VIEWS,
        "group_id": f"{step_name}/{case}",
        "status": "success"
    })

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    (OUTPUT_DIR / "render_summary.json").write_text(
        json.dumps(
            results,
            indent=4,
            ensure_ascii=False
        )
    )

print("\n===== BATCH RENDER COMPLETE =====")

print("전체 오류 상태:", len(results))
print("이미지 쌍:", len(results) * VIEWS)
print("전체 RGB 이미지:", len(results) * VIEWS * 2)
