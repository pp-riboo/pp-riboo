"""Read a bounded set of public ABO object-only catalog thumbnails, without an account."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO, TextIOWrapper
from pathlib import Path
import csv
import gzip
import hashlib
import json
import urllib.request

from PIL import Image, ImageOps
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = "https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/"
# Disjoint product types keep color/size variants of a family in the same split.
TRAIN = set("CHAIR TABLE LAMP LIGHT_FIXTURE KITCHEN TABLEWARE COOKWARE KNIFE CUTTING_BOARD PAN POT BAKING_PAN BOWL DESK LUGGAGE STORAGE_BOX LAUNDRY_HAMPER PLANTER PILLOW HOME_FURNITURE_AND_DECOR SHELF SOFA RUG OTTOMAN BOTTLE FOOD_STORAGE_CONTAINER VASE".split())
DEV = set("STOOL BENCH DRESSER CABINET MIRROR BOOKCASE KETTLE BASKET TEAPOT MUG BAKING_DISH TRASH_CAN CLOCK CUTLERY DRINKING_CUP SAUTE_FRY_PAN".split())
# Prefer classes whose main product photograph has no human model or writing.
TRAIN -= {"KITCHEN","TABLEWARE","HOME_FURNITURE_AND_DECOR"}


def request(key):
    with urllib.request.urlopen(BASE + key, timeout=25) as stream:
        return stream.read()


def main():
    target = HERE/"abo"
    target.mkdir(exist_ok=True)
    if (target/"manifest.json").exists():
        raise FileExistsError("Acquisition already complete")
    license_bytes = request("LICENSE-CC-BY-4.0.txt")
    (target/"LICENSE.txt").write_bytes(license_bytes)
    groups = defaultdict(set)
    for index in range(8):
        listing = request(f"listings/metadata/listings_{index}.json.gz")
        for line in gzip.decompress(listing).splitlines():
            row = json.loads(line)
            category = row.get("product_type", [{}])[0].get("value", "")
            if category in TRAIN | DEV and row.get("main_image_id"):
                groups[category].add(row["main_image_id"])
    ids = {}
    for category, candidates in sorted(groups.items()):
        for code in sorted(candidates, key=lambda x: hashlib.sha256(x.encode()).digest())[:28]:
            ids.setdefault(code,category)
    raw = request("images/metadata/images.csv.gz")
    entries = []
    for row in csv.DictReader(TextIOWrapper(gzip.GzipFile(fileobj=BytesIO(raw)), encoding="utf-8")):
        if row["image_id"] in ids:
            entries.append((row["image_id"], row["path"], ids[row["image_id"]]))

    def download(entry):
        code, path, category = entry
        if ".." in path or not path.lower().endswith((".jpg", ".jpeg", ".png")):
            return None
        key = "images/small/" + path
        for attempt in range(3):
            try:
                content = request(key)
                break
            except OSError:
                if attempt == 2:
                    return None
        with Image.open(BytesIO(content)) as raw_image:
            image = ImageOps.exif_transpose(raw_image).convert("RGB")
        pixels = np.asarray(image)
        border = np.concatenate((pixels[0], pixels[-1], pixels[:,0], pixels[:,-1]))
        if (border.min(1)>220).mean() < .85 or min(image.size) < 55:
            return None
        output = target/(code+".png")
        image.save(output)
        return dict(id=code,path="abo/"+output.name,product_type=category,
                    split="train" if category in TRAIN else "dev",source_url=BASE+key,
                    hash=hashlib.sha256(output.read_bytes()).hexdigest())
    with ThreadPoolExecutor(max_workers=8) as pool:
        records = [r for r in pool.map(download, entries) if r is not None]
    if {r["split"] for r in records}!={"train","dev"}:
        raise ValueError("Missing ABO partition")
    (target/"manifest.json").write_text(json.dumps(dict(source="Amazon Berkeley Objects",license="CC BY 4.0",
        homepage=BASE+"index.html", records=records), indent=2),encoding="utf-8")
    from collections import Counter
    print("ABO",dict(Counter(r["split"] for r in records)),dict(Counter(r["product_type"] for r in records)))


if __name__ == "__main__":
    main()
