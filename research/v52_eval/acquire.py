"""Fetch only the preselected PIXIE frames; ground truth is opened after prediction."""
from io import BytesIO
import hashlib
import urllib.request
import cv2
import numpy as np
from PIL import Image
from protocol import HERE, RESEARCH, read, write, digest


def public_blob(commit, path, sha, max_bytes):
    url = f"https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/{commit}/{path}"
    with urllib.request.urlopen(url, timeout=45) as response:
        data = response.read(max_bytes+1)
    assert len(data)<=max_bytes
    assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest() == sha
    return data


def main():
    plan = read(HERE/"protocol.json")
    directory = HERE/"images"
    directory.mkdir(exist_ok=True)
    rows = []
    for case in plan["fresh"]:
        dest = directory / (case["id"]+".png")
        manifest = dest.with_suffix(".json")
        if manifest.exists():
            row = read(manifest)
            assert row["source"]==case["source"] and row["blob_sha"]==case["blob_sha"] and digest(dest)==row["image_sha256"]
        else:
            data = public_blob(plan["commit"],case["source"],case["blob_sha"],case["size"])
            with Image.open(BytesIO(data)) as original:
                orientation = original.getexif().get(274)
                rgb = np.asarray(original.convert("RGB"))
            h,w = rgb.shape[:2]
            calib = read(RESEARCH/f"resources_v42/sources/{case['model']}-calibration.json")
            k = np.asarray(calib["intrinsics_mtx"], dtype=float)
            image = cv2.undistort(rgb,k,np.asarray(calib["dist_coeffs"]))
            size = tuple(round(v*640/max(h,w)) for v in (w,h))
            k[0] *= size[0]/w
            k[1] *= size[1]/h
            Image.fromarray(cv2.resize(image,size)).save(dest)
            with Image.open(dest) as clean:
                assert not clean.getexif()
            row = dict(case,image=dest.relative_to(RESEARCH).as_posix(),image_sha256=digest(dest),
                exif_orientation=orientation,intrinsic=k.tolist(),scope="fresh14")
            write(manifest,row)
        rows.append(row)
    write(HERE/"acquired.json",dict(rows=rows,protocol_sha256=digest(HERE/"protocol.json")))
    print("Verified",len(rows),"public evaluation photos")


if __name__ == "__main__":
    main()
