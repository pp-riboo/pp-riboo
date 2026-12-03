"""Render measured comparison.json, never placeholder or invented metrics."""
from pathlib import Path
import json
import os
import sys

AREA = Path(__file__).resolve().parent
ROOT = AREA.parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(AREA / ".mpl-cache"))
sys.path.insert(0, str(AREA / ".deps"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def main():
    report = json.loads((AREA / "comparison.json").read_text(encoding="utf-8"))
    # Reuse the font already bundled with this project; do not edit system fonts.
    fonts = list((ROOT / "unity/Assets/Yaneodo/Resources/Fonts").glob("*.otf"))
    fonts += list((ROOT / "unity/Assets/Yaneodo/Resources/Fonts").glob("*.ttf"))
    if fonts:
        font_manager.fontManager.addfont(str(fonts[0]))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(fonts[0])).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    sections = report["sections"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=150)
    for ax, section in zip(axes.flat, sections):
        rows = section["plot_rows"]
        y = np.arange(len(rows))
        old = [row["previous"] for row in rows]
        new = [row["improved"] for row in rows]
        if not all(0 <= n <= 1 for n in old + new):
            raise ValueError("Expected real finite rates in [0,1]")
        ax.barh(y - .17, old, .3, color="#94A3B8", label="이전 방법")
        ax.barh(y + .17, new, .3, color="#147D92", label="재학습 방법")
        for offset, values in ((-.17, old), (.17, new)):
            for yy, value in zip(y, values):
                ax.text(min(value + .015, .99), yy + offset, f"{value:.3f}", va="center", fontsize=10,
                        ha="right" if value > .94 else "left")
        ax.set(yticks=y, yticklabels=[r["label"] for r in rows], xlim=(0, 1.08))
        ax.set_title(section["title"] + "\n" + section["sample_note"], loc="left", fontsize=12, pad=15)
        ax.set_xticks([0, .25, .5, .75, 1])
        ax.grid(axis="x", color="#E5E7EB", linewidth=.7)
        ax.set_axisbelow(True)
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[len(sections):]:
        ax.set_visible(False)
    fig.suptitle("실제 사진·영상에서 이전 방법과 재학습 방법 비교", x=.05, ha="left", fontsize=19)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(.98, .99), ncol=2, frameon=False)
    fig.text(.05, .035, "표시 지표는 높을수록 좋음 · 원시 분류 비교이며 조립 승인 성능이 아님\n"
             "기존 시험셋 재사용과 새 레고 범주 확인을 구분함 · 오경보·판단 보류·불확실성은 보고서 참조", fontsize=10, color="#475569")
    fig.tight_layout(rect=(.02, .09, .98, .92), h_pad=2.8, w_pad=3)
    output = ROOT / "docs/previews/model-improvement.png"
    fig.savefig(output, facecolor="white")
    fig.savefig(output.with_suffix(".svg"), facecolor="white")
    print(output)


if __name__ == "__main__":
    main()
