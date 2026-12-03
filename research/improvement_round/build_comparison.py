"""Independently recompute paired raw metrics from saved real predictions."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

AREA = Path(__file__).resolve().parent
ROOT = AREA.parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def binary(labels, predicted, decisions):
    c = [[0, 0], [0, 0]]
    for y, p in zip(labels, predicted):
        c[int(y)][int(p)] += 1
    tn, fp = c[0]
    fn, tp = c[1]
    f1 = lambda hit, other: 2 * hit / max(1, 2 * hit + other)
    return {"samples": len(labels), "normal": tn + fp, "errors": tp + fn,
            "confusion_matrix": c, "macro_f1": (f1(tp, fp + fn) + f1(tn, fp + fn)) / 2,
            "error_f1": f1(tp, fp + fn), "error_recall": tp / (tp + fn),
            "normal_specificity": tn / (tn + fp), "normal_false_alarm_rate": fp / (tn + fp),
            "error_hits": tp, "normal_false_alarms": fp,
            "coverage": sum(d != "uncertain" for d in decisions) / len(labels),
            "error_as_normal_candidate": sum(y and d == "normal_candidate" for y, d in zip(labels, decisions)),
            "decisions": dict(Counter(decisions))}


def auc(labels, scores):
    positives = [s for y, s in zip(labels, scores) if y]
    negatives = [s for y, s in zip(labels, scores) if not y]
    return sum((p > n) + .5 * (p == n) for p in positives for n in negatives) / (len(positives) * len(negatives))


def section(title, note, previous, improved, primary="macro_f1"):
    label = "범주 평균 AUROC" if primary == "category_mean_auroc" else "Macro-F1"
    rows = [(label, primary), ("오류 재현율", "error_recall"), ("정상 구분율", "normal_specificity")]
    return {"title": title, "sample_note": note, "previous": previous, "improved": improved,
            "plot_rows": [{"label": label, "previous": previous[key], "improved": improved[key]} for label, key in rows],
            "raw_metric_changes": {k: improved[k] - previous[k] for k in
                (primary, "macro_f1", "error_f1", "error_recall", "normal_false_alarm_rate", "coverage")}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assembly-version", choices=["v2", "v3"], default="v3")
    args = parser.parse_args()
    version = args.assembly_version
    sources = []

    def source(relative):
        path = ROOT / relative
        sources.append({"path": relative, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        return read(path)

    old_rows = source("research/assembly_errors/results/predictions.json")
    old = {r["path"]: r for r in old_rows if r["split"] == "test"}
    rows = [r for r in source(f"research/assembly_errors_{version}/results/predictions.json") if r["split"] == "test"]
    assert len(rows) == 79 and set(old) == {r["path"] for r in rows}
    labels = [r["label"] for r in rows]
    assert labels == [old[r["path"]]["label"] for r in rows]
    old_metrics = binary(labels, [old[r["path"]]["scores"][1] >= .5 for r in rows], [old[r["path"]]["decision"] for r in rows])
    new_metrics = binary(labels, [r[f"{version}_error_score"] >= .5 for r in rows], [r[f"{version}_decision"] for r in rows])
    declared = source(f"research/assembly_errors_{version}/results/comparison.json")
    assert abs(new_metrics["macro_f1"] - declared["metrics"]["test"][version]["macro_f1"]) < 1e-7
    sections = [section(f"조립 사진 · 기존 v1 / 재학습 {version}", "기존 시험 79장 재사용 · 오류 26 / 정상 53", old_metrics, new_metrics)]

    mad = source("research/lego_mad_v3/results/evaluation.json")
    for cohort, title, note in (
        ("exploratory_reused_test", "레고 · 기존 3종", "기존 시험 73장 재사용 · 누락 58 / 정상 15"),
        ("fresh_category_confirmation", "레고 · 새 2종", "새 확인 54장 · 두 방법 모두 같은 정상 자료로 학습")):
        rows = [r for r in mad["rows"] if r["cohort"] == cohort]
        labels = [r["label"] for r in rows]
        metrics = []
        for method in ("v2", "foreground_bidirectional"):
            values = [r["methods"][method] for r in rows]
            m = binary(labels, [v["distance"] > v["threshold"] for v in values], [v["decision"] for v in values])
            cats = sorted({r["category"] for r in rows})
            per_category = [auc([r["label"] for r in rows if r["category"] == c],
                                [r["methods"][method]["distance"] for r in rows if r["category"] == c]) for c in cats]
            m["category_mean_auroc"] = sum(per_category) / len(per_category)
            metrics.append(m)
        sections.append(section(title, note, *metrics, primary="category_mean_auroc"))

    rows = source("research/video_errors_v2/results/test-predictions.json")
    old = {r["id"]: r for r in source("research/video_errors/results/predictions.json") if r["split"] == "test"}
    assert len(rows) == 49 and set(old) == {r["id"] for r in rows}
    labels = [r["label"] for r in rows]
    assert labels == [old[r["id"]]["label"] for r in rows]
    before = [old[r["id"]] for r in rows]
    old_metrics = binary(labels, [r["scores"][1] > r["scores"][0] for r in before], [r["decision"] for r in before])
    new_metrics = binary(labels, [r["scores"][1] > r["scores"][0] for r in rows], [r["decision"] for r in rows])
    declared = source("research/video_errors_v2/results/metrics.json")
    assert abs(new_metrics["macro_f1"] - declared["new_test"]["macro_f1"]) < 1e-7
    sections.append(section("실제 작업 영상 · v1 / v2", "기존 시험 49구간 재사용 · 실수 5 / 정상 44", old_metrics, new_metrics))
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "assembly_version": version,
              "scope": "Raw benchmark classification and original calibrated decision bands, not released API decisions or physical assembly approval.",
              "sources": sources, "sections": sections,
              "limitations": ["Previously observed tests are reused comparisons.",
                "New LEGO categories are reference adaptation within the same source, not independent capture sessions.",
                "Small and correlated samples do not establish deployed accuracy.",
                "Released failed models keep real scores but abstain; zero released mistakes does not mean useful detection."]}
    (AREA / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["| 비교 대상 | 원시 분류 오류 적중(이전 → 재학습) | 정상 오경보(이전 → 재학습) | Macro-F1(이전 → 재학습) |",
             "|---|---:|---:|---:|"]
    for s in sections:
        a, b = s["previous"], s["improved"]
        lines.append(f'| {s["title"]} | {a["error_hits"]}/{a["errors"]} → {b["error_hits"]}/{b["errors"]} | '
                     f'{a["normal_false_alarms"]}/{a["normal"]} → {b["normal_false_alarms"]}/{b["normal"]} | '
                     f'{a["macro_f1"]:.4f} → {b["macro_f1"]:.4f} |')
    lines.extend(["", "보류·연결판 판정을 적용하기 전의 원시 분류 비교이며, 실제 API 오류 감지 건수가 아니다. "
                       "표의 F1·재현율은 사진/구간 합산 기준이고, 그래프의 MAD AUROC만 범주별 동일 가중 평균이다."])
    (AREA / "comparison-table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
