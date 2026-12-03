"""Blindly choose a few public test photographs. Retain only published catalogue crops."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import sys
import urllib.request
import zipfile
from PIL import Image

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"real_v51_data"))
from inspect_archive import HttpRanges,member

LINK="https://www.tramacsoft.com/wp-content/uploads/2022/12/brickognize_dataset.zip"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def put(name,data):
    (ROOT/name).write_text(json.dumps(data,indent=2),encoding="utf-8")


def archive():
    req=urllib.request.Request(LINK,headers={"Range":"bytes=0-0"})
    with urllib.request.urlopen(req,timeout=25) as response:
        if response.status!=206:
            raise RuntimeError("Source did not accept sparse retrieval")
        size=int(response.headers["Content-Range"].split("/")[-1])
    source=HttpRanges(LINK,size,budget=90_000_000)
    return source,zipfile.ZipFile(source)


def index():
    assert (ROOT/"frozen.json").exists()
    src,z=archive()
    entries=z.infolist()
    metadata=[f for f in entries if f.filename.lower().endswith(".json")]
    info=[]
    for row in metadata:
        if row.compress_size>8_000_000:
            continue
        data=json.loads(member(src,row))
        if not {"images","categories","annotations"}.issubset(data):
            continue
        info.append(dict(member=row.filename,photos=len(data["images"]),labels=len(data["annotations"]),
                         category_labels=[c["name"] for c in data["categories"]],image_example=data["images"][0]["file_name"]))
    put("brickinspector-index.json",dict(source=LINK,role="official test only",zip_bytes=src.size,
          entries=len(entries),examples=[f.filename for f in entries[:12]],annotations=info))
    print("annotations:",[(i["member"],i["photos"],i["category_labels"][:6]) for i in info],flush=True)


if __name__=="__main__":
    index()
