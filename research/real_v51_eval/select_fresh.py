"""Choose untouched product/condition groups from metadata, without reading RGB/poses."""
from collections import defaultdict
from pathlib import PurePosixPath
import hashlib
import re
from shared_eval import ROOT, RESEARCH, PREVIOUS, read, write, digest

RAW_PATH = re.compile(r'dataset/model[1-4]/data/[^/\s"\\]+/[^/\s"\\]+\.(?:JPG|jpg|png)')
AXES = ("color", "clutter", "assembly_mistake", "assembly_mistake_with_clutter")
MODELS = ("model1", "model2", "model3", "model4")


def frame_key(path):
    number = re.search(r"(\d+)$", PurePosixPath(path).stem)
    return (path.rsplit("/", 1)[0], int(number.group(1)) if number else None)


def main():
    assert not (ROOT / "selection-frozen.json").exists()
    prior = read(PREVIOUS / "evaluation-selection.json")
    tree_path = RESEARCH / "external_v18/source/PIXIE-dataset-tree.json"
    tree = read(tree_path)
    rows = {r["path"]: r for r in tree["tree"] if RAW_PATH.fullmatch(r["path"])}
    used = {r["path"] for r in prior["fresh_cases"]}
    for item in prior["prior_metadata"]:
        path = RESEARCH / item["path"]
        assert digest(path) == item["sha256"]
        used.update(RAW_PATH.findall(path.read_text(encoding="utf-8").replace("\\", "/")))
    public_dir = RESEARCH / "external_v18/public/pixie"
    used.update(p.relative_to(public_dir).as_posix() for p in (public_dir / "dataset").rglob("*")
                if p.is_file() and p.suffix.lower() in {".jpg", ".png"} and "/data/" in p.as_posix())
    used = {path for path in used if path in rows}
    hashes = {rows[path]["sha"] for path in used}
    frame_numbers = defaultdict(list)
    for path in used:
        group, number = frame_key(path)
        if number is not None:
            frame_numbers[group].append(number)
    bins = defaultdict(list)
    for path, item in rows.items():
        if path in used or item["sha"] in hashes:
            continue
        group, number = frame_key(path)
        if number is None:
            continue
        distance = min((abs(number - n) for n in frame_numbers[group]), default=100000)
        if distance < 2:
            continue
        _, model, _, folder, _ = path.split("/")
        kind = re.sub(r"_?\d+$", "", folder)
        bins[(kind, model)].append((distance, hashlib.sha256(("v51:" + path).encode()).hexdigest(), item))
    cases = []
    for kind in AXES:
        if not all(bins[(kind, model)] for model in MODELS):
            continue
        for model in MODELS:
            distance, _, item = max(bins[(kind, model)], key=lambda r: (r[0],r[1]))
            cases.append(dict(id=f"{model}-{kind}-v51fresh",model=model,category=kind,
                              source=item["path"],blob_sha=item["sha"],size=item["size"],nearest_prior_frame_gap=distance))
    assert len(cases) == len({r["blob_sha"] for r in cases})
    assert sum(r["size"] for r in cases) <= 60_000_000
    write(ROOT / "evaluation-selection.json", dict(existing_paths=len(used), existing_blob_count=len(hashes),
          commit=tree["sha"], cases=cases, capacity={f"{k}/{m}":len(bins[k,m]) for k in AXES for m in MODELS},
          rule="Retain conditions with nonadjacent unused frames in every product. For each take largest distance from previously used frame numbers in the same subfolder, tie by fixed path hash. No replacement after image access.",
          new_products=False,new_source=False, independent_capture_sessions_verified=False,
          near_duplicate_note="Byte-identical and immediately adjacent same-sequence frames excluded. Remaining same-session visual similarity may persist.",
          primary_preprocessing="prior PIL raw-orientation RGB; record EXIF orientation integer only; separately report unchanged-direction subset",
          answers_read=False,rgb_read=False,total_bytes=sum(r["size"] for r in cases)))
    write(ROOT / "selection-frozen.json",dict(selection_sha256=digest(ROOT/"evaluation-selection.json"),
          selector_sha256=digest(Path(__file__)),tree_sha256=digest(tree_path)))
    print([(r["id"],r["nearest_prior_frame_gap"]) for r in cases],len(used))


if __name__ == "__main__":
    from pathlib import Path
    main()
