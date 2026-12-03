"""Read a single real-camera frame per independent public tabletop recording source."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
from urllib import request, parse
import tempfile
from PIL import Image
import imageio_ffmpeg
from collect import HERE, STAGING, save

SETS = {
    700000003: "openrob-furg/openarm-single-pick-place-lego-chest",
    700000004: "reisato80/lego-pick-and-place-v1",
    700000005: "andreaskoepf/dk1_duplo_in_box_one_2026-04-09",
    700000006: "rems3n/pick-place-lego",
    700000010: "lerobot/svla_so101_pickplace",
    700000012: "aaronsu11/so100_lego",
    700000013: "shreyasgite/so100_legocube_50",
    700000019: "aractingi/pick_place_lego_cube",
    700000025: "hrhraj/so100_lego_figure_with_boxes",
}


def http(url, size, byte_range=None):
    headers = {"User-Agent": "ObjectCategoryResearch/1.0"}
    if byte_range:
        headers["Range"] = "bytes=" + byte_range
    req = request.Request(url, headers=headers)
    with request.urlopen(req, timeout=25) as res:
        data = res.read(size + 1)
        if len(data) > size:
            raise ValueError("Download limit exceeded")
        return data, res.headers


def source(record, known=None, dest=None):
    code, name = record
    api = "https://huggingface.co/api/datasets/" + name + ("/revision/" + known["revision"] if known else "")
    details = json.loads(http(api, 10_000_000)[0])
    if details["cardData"].get("license") != "apache-2.0" or details.get("gated"):
        raise ValueError("No ungated Apache-2.0 declaration")
    revision = details["sha"]
    candidates = [x["rfilename"] for x in details["siblings"] if x["rfilename"].endswith(".mp4") and x["rfilename"].startswith("videos/")]
    def rank(path):
        path = path.lower()
        choices = ["head", "chest", "top", "primary", "front", "side", "wrist"]
        return min((i for i,k in enumerate(choices) if k in path), default=6), path
    selected = known["camera_file"] if known else min(candidates, key=rank)
    if selected not in candidates:
        raise ValueError("Previously locked media unavailable")
    base = "https://huggingface.co/datasets/" + name
    remote = base + "/resolve/" + revision + "/" + parse.quote(selected, safe="/._")
    allowance = 3 * 1024 * 1024
    data, headers = http(remote, allowance, "0-" + str(allowance - 1))
    total = int(headers.get("Content-Range", "0/" + str(len(data))).rsplit("/",1)[-1])
    if total > 1024**3:
        raise ValueError("Media outside the bounded size")
    # MP4 atoms typically put the index at the end. Decode from the initial
    # real frames, downloading only the byte ranges used by the demuxer.
    with tempfile.TemporaryDirectory(dir=HERE if dest else STAGING) as td:
        target = Path(td) / "partial.mp4"
        with target.open("wb") as f:
            f.write(data)
            if total > len(data) and b"moov" not in data[:20000]:
                start = max(len(data), total - allowance)
                tail, tail_headers = http(remote + "?download=true", allowance, f"{start}-{total-1}")
                if not tail_headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                    raise ValueError("Range not honored")
                f.seek(start)
                f.write(tail)
        frame = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v","error","-threads","1","-i",str(target),
            "-frames:v","1","-f","image2pipe","-vcodec","png","pipe:1"],capture_output=True,timeout=30)
        if frame.returncode or not frame.stdout:
            raise ValueError("RGB frame decode failed")
    with Image.open(BytesIO(frame.stdout)) as im:
        clean = im.convert("RGB")
        clean.thumbnail((560,560), Image.Resampling.LANCZOS)
        rgb = Image.frombytes("RGB",clean.size,clean.tobytes())
        rgb.save(dest if dest else STAGING / f"{code}.jpg", quality=93,subsampling=0)
    return dict(id=code, title=name.split("/")[-1], artist=name.split("/")[0],
                source=base+"/tree/"+revision, original=remote, license="Apache-2.0",
                license_url="https://www.apache.org/licenses/LICENSE-2.0",
                category="recorded real robot tabletop camera", label="lego", revision=revision,
                camera_file=selected, frame_index=0, source_type="robot_video",
                first_video_bytes_sha256=hashlib.sha256(data).hexdigest())


def safe(record):
    try:
        row=source(record)
        print(record[0], "decoded", flush=True)
        return row
    except Exception as e:
        print(record[0],type(e).__name__,str(e)[:70],flush=True)
        return None


def restore(item, original, dest):
    publisher=original["artist"]
    name=publisher+"/"+original["title"]
    with tempfile.TemporaryDirectory(dir=HERE) as td:
        local=Path(td)/"frame.jpg"
        receipt=source((original["id"],name),known=original,dest=local)
        if receipt["first_video_bytes_sha256"]!=original["first_video_bytes_sha256"]:
            raise ValueError("Original video data has changed")
        if original["id"]==700000006:
            with Image.open(local) as im:
                rgb=im.copy()
            rgb.paste((0,0,0),(415,0,560,18))
            rgb.save(local,quality=93,subsampling=0)
        frame=local.read_bytes()
        if hashlib.sha256(frame).hexdigest()!=item["sha256"]:
            raise ValueError("Decoded frame differs from the frozen input")
        dest.write_bytes(frame)

if __name__ == "__main__":
    if (HERE/"frozen.json").exists():
        raise ValueError("Already frozen")
    path = STAGING/"robots.json"
    rows = json.loads(path.read_bytes()) if path.is_file() else []
    got = {r["id"] for r in rows}
    with ThreadPoolExecutor(max_workers=3) as executor:
        rows.extend(r for r in executor.map(safe, ((k,v) for k,v in SETS.items() if k not in got)) if r is not None)
    save(STAGING/"robots.json",rows)
