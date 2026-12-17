
import sys
import json
import subprocess
import tempfile

from pathlib import Path
from collections import Counter


# ==========================================
# 1. 경로 설정
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

BLENDER = (
    Path.home()
    / "blender/blender-4.2.1-macos-arm64"
    / "Blender.app/Contents/MacOS/Blender"
)

SCRIPTS = ROOT / "scripts"

NORMAL_DIR = ROOT / "models" / "normal" / "truck"

ERROR_DIR = ROOT / "models" / "errors_v4" / "truck"

PARTS_DIR = ROOT / "assets" / "parsed_parts"

BLEND_DIR = ROOT / "models" / "blend_42"

LOG_DIR = ROOT / "logs" / "blend_conversion_42"

LOG_DIR.mkdir(parents=True, exist_ok=True)

if not BLENDER.is_file():
    raise FileNotFoundError(BLENDER)


# ==========================================
# 2. 외부 명령어 실행
# ==========================================

def run_command(command, log_path):

    command = [str(x) for x in command]

    log_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with log_path.open(
        "a",
        encoding="utf-8"
    ) as log:

        log.write("\n" + "=" * 70 + "\n")
        log.write("COMMAND:\n")
        log.write(repr(command) + "\n\n")
        log.flush()

        subprocess.run(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True
        )


# ==========================================
# 3. 정상 및 오류 모델 탐색
# ==========================================

normal_models = sorted(
    NORMAL_DIR.glob("step_*.mpd")
)

error_models = sorted(
    ERROR_DIR.glob("step_*/*/model.mpd")
)

error_labels = sorted(
    ERROR_DIR.glob("step_*/*/label.json")
)

print("\n===== DATASET MODEL DISCOVERY =====")

print(f"정상 모델: {len(normal_models)}개")
print(f"오류 모델: {len(error_models)}개")

if len(normal_models) != 29:
    raise RuntimeError("정상 모델 수 불일치")

if len(error_models) != 115:
    raise RuntimeError("오류 모델 수 불일치")

if {p.parent for p in error_models} != {
    p.parent for p in error_labels
}:
    raise RuntimeError("오류 모델과 라벨 구성 불일치")


# ==========================================
# 4. 정상 부품 JSON 생성
# ==========================================

print("\n===== PARSE NORMAL PARTS =====")

for model in normal_models:

    step = int(model.stem.split("_")[-1])

    print(
        f"STEP {step:03d} 부품 분석",
        flush=True
    )

    run_command(
        [
            sys.executable,
            SCRIPTS / "parse_parts.py",
            "--step",
            step
        ],
        LOG_DIR / f"parse_step_{step:03d}.log"
    )

    parts_file = (
        PARTS_DIR / f"truck_step_{step:03d}.json"
    )

    if not parts_file.is_file():
        raise FileNotFoundError(parts_file)


# ==========================================
# 5. 작업 목록 생성
# ==========================================

jobs = []

# 정상 모델
for model in normal_models:

    step = int(model.stem.split("_")[-1])

    jobs.append({
        "name": f"normal_step_{step:03d}",
        "step": step,
        "type": "normal",
        "input": model,
        "label": None,
        "output": (
            BLEND_DIR / "normal" / "truck"
            / f"step_{step:03d}.blend"
        )
    })


# 오류 모델
for model in error_models:

    label_path = model.parent / "label.json"

    label = json.loads(
        label_path.read_text(encoding="utf-8")
    )

    step = int(label["target_step"])
    error_type = label["error_type"]

    if model.parent.parent.name != f"step_{step:03d}":
        raise RuntimeError(
            f"오류 라벨 단계 불일치: {label_path}"
        )

    if error_type not in {
        "missing",
        "wrong_position",
        "wrong_rotation"
    }:
        raise RuntimeError(
            f"지원하지 않는 오류: {error_type}"
        )

    jobs.append({
        "name": (
            f"step_{step:03d}_"
            f"{model.parent.name}"
        ),
        "step": step,
        "type": error_type,
        "input": model,
        "label": label_path,
        "output": (
            BLEND_DIR / "errors" / "truck"
            / f"step_{step:03d}"
            / f"{model.parent.name}.blend"
        )
    })


# ==========================================
# 6. 개별 모델 변환 및 매칭
# ==========================================

def process_model(job, log_path):

    step = job["step"]

    parts_path = (
        PARTS_DIR / f"truck_step_{step:03d}.json"
    )

    output = job["output"]

    # 이미 렌더링 및 라벨 검증을 통과한 모델 재사용
    if output.is_file() and output.stat().st_size > 0:
        print(f"[SKIP] 이미 존재하는 모델: {job['name']}")
        return

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with tempfile.TemporaryDirectory(
        prefix="lego_convert_",
        dir=output.parent
    ) as temp:

        temp_dir = Path(temp)

        raw_blend = temp_dir / "raw.blend"
        matched_blend = temp_dir / "matched.blend"

        # MPD → 임시 BLEND
        run_command(
            [
                BLENDER,
                "-b",
                "--python-exit-code", "1",
                "--python",
                SCRIPTS / "convert_models.py",
                "--",
                "--input", job["input"],
                "--output", raw_blend
            ],
            log_path
        )

        if not raw_blend.is_file():
            raise RuntimeError(
                "임시 BLEND 생성 실패"
            )

        # Instance ID 매칭
        command = [
            BLENDER,
            "-b", raw_blend,
            "--python-exit-code", "1",
            "--python",
            SCRIPTS / "match_instances.py",
            "--",
            "--parts", parts_path,
            "--output", matched_blend
        ]

        if job["label"] is not None:

            command.extend([
                "--label",
                job["label"]
            ])

        run_command(
            command,
            log_path
        )

        if not matched_blend.is_file():
            raise RuntimeError(
                "매칭 완료 BLEND 생성 실패"
            )

        # 모든 검사를 통과한 파일만 최종 저장
        matched_blend.replace(output)


# ==========================================
# 7. 전체 모델 처리
# ==========================================

results = []

total = len(jobs)

success_count = 0
failed_count = 0

print("\n===== BATCH CONVERSION START =====")
print(f"전체 작업 수: {total}")

for index, job in enumerate(jobs, start=1):

    name = job["name"]

    log_path = LOG_DIR / f"{name}.log"

    # 이전 실행 로그 초기화
    log_path.write_text("", encoding="utf-8")

    print(
        f"\n[{index}/{total}] "
        f"{name}",
        flush=True
    )

    result = {
        "name": name,
        "step": job["step"],
        "type": job["type"],
        "input": str(job["input"]),
        "output": str(job["output"]),
        "log": str(log_path)
    }

    try:

        process_model(
            job,
            log_path
        )

        result["status"] = "success"

        success_count += 1

        print(
            f"[SUCCESS] {name}",
            flush=True
        )

    except Exception as error:

        result["status"] = "failed"
        result["reason"] = str(error)

        failed_count += 1

        print(
            f"[FAILED] {name}: {error}",
            flush=True
        )

        print(f"로그: {log_path}")

    results.append(result)

    print(
        f"성공: {success_count} / "
        f"실패: {failed_count} / "
        f"남은 작업: {total - index}",
        flush=True
    )


# ==========================================
# 8. 결과 집계
# ==========================================

success_types = Counter(
    r["type"]
    for r in results
    if r["status"] == "success"
)

failed_types = Counter(
    r["type"]
    for r in results
    if r["status"] == "failed"
)

summary = {
    "total": total,
    "success": success_count,
    "failed": failed_count,
    "success_by_type": dict(success_types),
    "failed_by_type": dict(failed_types),
    "results": results
}

summary_path = LOG_DIR / "summary.json"

summary_path.write_text(
    json.dumps(
        summary,
        indent=4,
        ensure_ascii=False
    ),
    encoding="utf-8"
)


# ==========================================
# 9. 최종 결과 출력
# ==========================================

print("\n===== BATCH CONVERSION RESULT =====")

print(f"전체 모델: {total}")
print(f"변환 성공: {success_count}")
print(f"변환 실패: {failed_count}")

for model_type in [
    "normal",
    "missing",
    "wrong_position",
    "wrong_rotation"
]:

    print(
        f"{model_type:20} "
        f"성공={success_types[model_type]:3} "
        f"실패={failed_types[model_type]:3}"
    )

print(f"\n결과 저장: {summary_path}")

if failed_count:

    print("\n===== FAILED MODELS =====")

    for result in results:

        if result["status"] == "failed":

            print(result["name"])
            print(result["reason"])
            print(result["log"])
            print()

    sys.exit(1)

print("\n모든 모델 변환 및 매칭 완료")
