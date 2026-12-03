"""Acquire licensed photographs for a held-out category challenge. No model imports."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import re
import sys
import unicodedata
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "category_v54_external"))
from acquire import category, get_photo, read, save

GROUPS = {
    "lego": ["Lego robots", "Lego Mindstorms", "Lego Mindstorms NXT", "Lego Mindstorms EV3",
             "Lego Technic", "Lego Spike", "First Lego League", "Lego trains", "Lego vehicles",
             "Lego minifigures", "Lego models of aircraft"],
    "origami": ["Origami animals", "Origami objects", "Paper boats", "Paper airplanes", "Modular origami",
                "Origami crane", "Origami flowers", "Origami birds"],
    "other": ["Staplers", "Pencil sharpeners", "Tape dispensers", "Desk lamps",
              "Binder clips", "Pencil cases", "Toy cars", "Tangrams", "Building blocks"],
}
CATEGORIES_EXTRA = ["FIRST Lego League", "Lego models of trains", "Lego Castle", "Lego City", "Lego buildings",
                    "Lego Mindstorms NXT Monopoly", "Lego models of ships", "Lego models of motorcycles"]
STAGING = HERE / "staging"


def normalized(value):
    return re.sub(r"[^\w]+", "", unicodedata.normalize("NFKC", value).casefold())


def previous():
    old = read(HERE.parent / "category_v54_external" / "attribution.json")
    old += read(HERE.parent / "v52_photos" / "attribution.json")
    return ({str(r.get("commons_id", r["id"])) for r in old}, {r["original_sha1"] for r in old},
            {normalized(r["creator"]) for r in old})


def discover(only=None, extra=False):
    previous_ids, hashes, people = previous()
    pool = ({r["id"]: r for r in read(STAGING / "catalog.json")}
            if (STAGING / "catalog.json").exists() else {})
    with ThreadPoolExecutor(max_workers=3) as executor:
        groups = ([("lego", cat) for cat in CATEGORIES_EXTRA] if extra else
                  [(label, cat) for label, cats in GROUPS.items() for cat in cats if only is None or only == label])
        for rows in executor.map(category, groups):
            for row in rows:
                if str(row["id"]) in previous_ids or row["original_sha1"] in hashes or normalized(row["artist"]) in people:
                    continue
                pool.setdefault(row["id"], row)
    rows = list(pool.values())
    if len(rows) < 30:
        raise RuntimeError("Catalog unavailable or incomplete")
    STAGING.mkdir(exist_ok=True)
    save(STAGING / "catalog.json", rows)
    print("Eligible candidates", dict(Counter(r["label"] for r in rows)))


def preview(only=None, extra=False):
    rows = read(STAGING / "catalog.json")
    rng = random.Random(550420)
    for label in GROUPS:
        if only is not None and only != label:
            continue
        group = [r for r in rows if r["label"] == label and (not extra or r["category"] in CATEGORIES_EXTRA)]
        rng.shuffle(group)
        keep = []
        creators = Counter()
        for cap in (1, 2, 3):
            for row in group:
                creator = normalized(row["artist"])
                if creators[creator] >= cap or row in keep:
                    continue
                if len(keep) >= {"lego": 120, "origami": 46, "other": 48}[label]:
                    break
                keep.append(row)
                creators[creator] += 1
        with ThreadPoolExecutor(max_workers=4) as executor:
            got = list(executor.map(lambda r: get_photo(r, STAGING / (str(r["id"]) + ".jpg")), keep))
        found = [r for r, ok in zip(keep, got) if ok]
        for start in range(0, len(found), 24):
            page = found[start : start + 24]
            canvas = Image.new("RGB", (780, 150 * ((len(page) + 3) // 4)), "white")
            draw = ImageDraw.Draw(canvas)
            for i, row in enumerate(page):
                with Image.open(STAGING / (str(row["id"]) + ".jpg")) as im:
                    im.thumbnail((190, 127))
                    x, y = (i % 4) * 195, (i // 4) * 150
                    canvas.paste(im, (x, y))
                    draw.text((x, y + 128), str(row["id"]), fill="black")
            canvas.save(STAGING / (label + ("extra" if extra else "") + str(start // 24) + ".jpg"))
        print(label, "preview", len(found), flush=True)


def restore():
    import hashlib
    from robot_photos import restore as restore_video_frame
    (HERE/"images").mkdir(exist_ok=True)
    sources = read(HERE / "sources.json")
    for row, item in zip(sources, read(HERE / "inputs.json"), strict=True):
        dest=HERE/item["image"]
        if dest.is_file():
            if hashlib.sha256(dest.read_bytes()).hexdigest()!=item["sha256"]:
                raise ValueError("Existing evaluation image has changed")
            continue
        if row.get("source_type")=="robot_video":
            restore_video_frame(item,row,dest)
        elif not get_photo(row,dest,item["sha256"]):
            raise RuntimeError("Original rendition unavailable or changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("discover", "preview", "restore"))
    parser.add_argument("--only", choices=GROUPS)
    parser.add_argument("--extra", action="store_true")
    args = parser.parse_args()
    if (HERE / "frozen.json").exists() and args.action != "restore":
        parser.error("Fixtures frozen")
    if args.action == "restore":
        restore()
    else:
        {"discover": discover, "preview": preview}[args.action](args.only, args.extra)
