"""Discover public catalog entries by product name, without downloading whole image archives."""
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
from urllib.parse import urlencode, quote
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
S3 = "https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/"


def get(url, limit=90_000_000):
    with urlopen(Request(url, headers={"User-Agent":"Academic-vision-dataset-reader/1.0"}), timeout=45) as r:
        content=r.read(limit+1)
    if len(content)>limit:
        raise ValueError("Download exceeds declared limit")
    return content


def dump(path, data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf-8")


def abo():
    catalog=ET.fromstring(get(S3+"?list-type=2&prefix=listings/metadata/"))
    keys=[e.text for e in catalog.findall(".//{*}Key") if re.match(r"listings/metadata/listings_\d+\.json\.gz$",e.text)]
    def select(key):
        found=[]
        for line in gzip.decompress(get(S3+key)).splitlines():
            row=json.loads(line)
            name=" / ".join(v["value"] for v in row.get("item_name",[]) if v.get("language_tag","").startswith("en"))
            cat=row.get("product_type",[{}])[0].get("value","").lower()
            text=cat+" "+name.lower()
            if re.search(r"stapler|heftgerät|agrafeuse",text):
                kind="stapler"
            elif re.search(r"pencil.sharpener|pencil sharpener|taille.crayon",text):
                kind="sharpener"
            else:
                continue
            images=[row.get("main_image_id")]+row.get("other_image_id",[])
            found.append(dict(product=row["item_id"],kind=kind,name=name[:130],ids=[i for i in images if i]))
        return found
    with ThreadPoolExecutor(max_workers=4) as pool:
        found=[r for group in pool.map(select,keys) for r in group]
    ids={i for row in found for i in row["ids"]}
    index=csv.DictReader(io.TextIOWrapper(gzip.GzipFile(fileobj=io.BytesIO(get(S3+"images/metadata/images.csv.gz"))),encoding="utf-8"))
    image_paths={r["image_id"]:r["path"] for r in index if r["image_id"] in ids}
    for row in found:
        row["images"]={i:S3+"images/small/"+quote(image_paths[i]) for i in row.pop("ids") if i in image_paths}
    dump(HERE/"abo-products.json",found)
    from collections import Counter
    print(len(keys),Counter(r["kind"] for r in found),len(image_paths),flush=True)


if __name__=="__main__":
    abo()
