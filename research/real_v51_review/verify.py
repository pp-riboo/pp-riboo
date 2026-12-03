"""Check the preserved app and the provenance of v51's paired evaluation."""
from pathlib import Path
import hashlib
import json
import os

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
RESEARCH = HERE.parent


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    preserved = read(RESEARCH/"target_v50_review"/"preserved-before.json")["files"]
    for path, expected in preserved.items():
        assert sha(PROJECT/path) == expected, path
    for folder in ("proposals_v49_native", "target_v50_calibrated"):
        lock = read(RESEARCH / folder / ("cnn-frozen.json" if folder.startswith("proposals") else "frozen.json"))
        assert sha(RESEARCH/folder/"model.pt") == lock["model_sha256"]
    comparison = RESEARCH/"real_v51_eval"/"comparison.json"
    assert sha(comparison) == read(HERE/"paired.json")["comparison_sha256"]
    values = [os.environ.get(k, "").casefold() for k in ("USERPROFILE","USERNAME","COMPUTERNAME")]
    patterns = {text for value in values if len(value) >= 2 for text in (value, value.replace(chr(92),"/"))}
    patterns |= {json.dumps(text, ensure_ascii=True)[1:-1] for text in patterns}
    files = [PROJECT/"README.md", PROJECT/"docs"/"real-v51.md"]
    for folder in RESEARCH.glob("real_v51*"):
        files.extend(p for p in folder.rglob("*") if p.suffix.lower() in {".py",".json",".jsonl",".md",".txt",".log"} and p.is_file())
    hits = []
    for path in files:
        content = path.read_text(encoding="utf-8",errors="replace").casefold()
        if any(text in content for text in patterns):
            hits.append(path.relative_to(PROJECT).as_posix())
    assert not hits, hits
    result = dict(previous_files_preserved=len(preserved), parent_checkpoints_verified=2, paired_comparison_verified=True,
                  text_files_scanned=len(files), host_identifier_matches=len(hits), app_applied=False)
    (HERE/"verification.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
