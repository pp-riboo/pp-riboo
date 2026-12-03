"""Fetch only the authors' separately public, licensed web examples.

The full Dataverse distribution requires a guestbook. This script neither
submits that form nor accesses its files. All writes remain in this directory.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import random
import re
import urllib.request
from PIL import Image

ROOT = Path(__file__).resolve().parent
SEED = 20261127
RAW = "https://raw.githubusercontent.com/tohoku-nlp/OrigamiTrace/"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local(path: Path) -> Path:
    path = path.resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Refusing output outside OrigamiTrace research directory")
    return path


def write_json(path: Path, value) -> None:
    local(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def fetch(entry: dict, commit: str) -> dict:
    relative = PurePosixPath(entry["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Invalid source path")
    path = local(ROOT / "public-source" / relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    url = RAW + commit + "/" + relative.as_posix()
    data = path.read_bytes() if path.exists() else None
    if data is None or len(data) != entry["size"] or blob_sha(data) != entry["sha"]:
        req = urllib.request.Request(url, headers={"User-Agent": "Yaneodo-public-research/1.0"})
        with urllib.request.urlopen(req, timeout=45) as response:
            data = response.read(entry["size"] + 1)
        if len(data) != entry["size"] or blob_sha(data) != entry["sha"]:
            raise ValueError(f"Published Git blob checksum/size mismatch: {relative}")
        partial = path.with_suffix(path.suffix + ".partial")
        partial.write_bytes(data)
        partial.replace(path)
    return {"source_path": relative.as_posix(), "path": path.relative_to(ROOT).as_posix(),
            "url": url, "bytes": len(data), "git_blob_sha1": entry["sha"],
            "sha256": hashlib.sha256(data).hexdigest()}


def prepare() -> dict:
    tree = json.loads((ROOT / "public-source-tree.json").read_text(encoding="utf-8"))
    if sum(item["size"] for item in tree["files"]) > 8_000_000:
        raise ValueError("Unexpected source expansion; public preview budget is 8 MB")
    with ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(lambda item: fetch(item, tree["commit"]), tree["files"]))
    by_source = {item["source_path"]: item for item in files}
    html = (ROOT / "public-source/docs/index.html").read_text(encoding="utf-8")
    if "The dataset is released under" not in html or "https://creativecommons.org/licenses/by-sa/4.0/" not in html:
        raise ValueError("License evidence changed; review before use")
    match = re.search(r'<script[^>]+id="ex-data"[^>]*>(.*?)</script>', html, re.S)
    if not match:
        raise ValueError("Missing structured public example data")
    designs = json.loads(match.group(1))
    names = sorted(d["id"] for d in designs)
    if len(names) != 4 or len(set(names)) != 4:
        raise ValueError("This pilot expects exactly four public example designs")
    random.Random(SEED).shuffle(names)
    groups = {"train": names[:2], "val": names[2:3], "test": names[3:]}
    assignment = {name: split for split, members in groups.items() for name in members}
    records, seen_hashes = [], {}
    for design in sorted(designs, key=lambda d: d["id"]):
        if len(design["steps"]) < 2 or design["steps"][-1][1] != "Finished.":
            raise ValueError("Incomplete public sequence; progress target is invalid")
        for index, (filename, instruction) in enumerate(design["steps"]):
            source = "docs/static/images/explorer/" + design["id"] + "/" + filename
            item = by_source[source]
            split = assignment[design["id"]]
            previous = seen_hashes.setdefault(item["sha256"], split)
            if previous != split:
                raise ValueError("Exact duplicate image across design splits")
            with Image.open(ROOT / item["path"]) as im:
                im.verify()
            with Image.open(ROOT / item["path"]) as im:
                width, height = im.size
            records.append({**item, "image_id": filename[:-4], "design_id": design["id"],
                            "source_design_name": design["name"], "difficulty": design["level"],
                            "step_index": index, "state_count": len(design["steps"]),
                            "relative_progress": index / (len(design["steps"]) - 1),
                            "next_operation_text": instruction, "split": split,
                            "width": width, "height": height, "license": "CC-BY-SA-4.0",
                            "label_scope": "normal_demonstration_relative_progress_only"})
    result = {"schema_version": 1, "dataset": "OrigamiTrace public web examples only",
              "source_commit": tree["commit"], "seed": SEED,
              "split_unit": "entire_design", "groups": groups, "records": records,
              "image_count": len(records), "image_bytes": sum(r["bytes"] for r in records),
              "license": "CC-BY-SA-4.0", "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
              "attribution": "OrigamiTrace Authors (Numaya et al., 2026), Tohoku NLP",
              "source": "https://tohoku-nlp.github.io/OrigamiTrace/",
              "doi": "https://doi.org/10.7910/DVN/V6T9LX",
              "changes": "Original downscaled website JPEG bytes unchanged; progress labels and split added.",
              "full_distribution_access": {"downloaded": False, "guestbook_submitted": False,
                  "http_status": 400,
                  "message": "You may not download this file without the required Guestbook response for guestbookID 731.",
                  "user_choice": "Continue with public sources without submitting personal information."}}
    destination = ROOT / "dataset.json"
    if destination.exists():
        old = json.loads(destination.read_text(encoding="utf-8"))
        if old != result:
            raise ValueError("Existing frozen dataset differs; do not silently replace its split")
    else:
        write_json(destination, result)
    write_json(ROOT / "source-provenance.json", {"commit": tree["commit"], "files": files})
    return result


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    result = prepare()
    print(json.dumps({key: result[key] for key in ("image_count", "image_bytes", "groups", "license")}, indent=2))


if __name__ == "__main__":
    main()
