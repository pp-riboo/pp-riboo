"""Independently prepare an external real-camera presence/removal challenge from DROID."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
import imageio_ffmpeg
from PIL import Image, ImageDraw

HERE=Path(__file__).resolve().parent
REPO="https://huggingface.co/datasets/IPEC-COMMUNITY/droid_lerobot"
CAM="observation.images.exterior_image_1_left"


def get(url, max_size=16_000_000):
    with urlopen(Request(url,headers={"User-Agent":"Public-robotics-research/1.0"}),timeout=40) as f:
        raw=f.read(max_size+1)
        if len(raw)>max_size:
            raise ValueError("Resource outside local review limit")
        return raw, f.headers


def write(path,value):
    path.write_text(json.dumps(value,indent=2),encoding="utf-8")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def frames(raw, indices):
    # Use a seekable temporary source for MP4 files whose header is at the tail.
    with TemporaryDirectory(dir=HERE) as folder:
        source=Path(folder)/"segment.mp4"
        source.write_bytes(raw)
        p=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-threads","1","-i",str(source),
            "-threads","1","-f","rawvideo","-pix_fmt","rgb24","pipe:1"],capture_output=True,timeout=40)
    if p.returncode: raise ValueError(p.stderr.decode(errors="replace")[-300:])
    w,h=320,180
    step=w*h*3
    assert len(p.stdout)%step==0 and len(p.stdout)>2*step
    total=len(p.stdout)//step
    ids=indices if indices else [round(f*(total-1)) for f in (0,.18,.35,.5,.68,.84,1)]
    return total,[(n,Image.frombytes("RGB",(w,h),p.stdout[n*step:(n+1)*step])) for n in ids]


def probe():
    _,headers=get(REPO+"/resolve/main/meta/info.json")
    revision=headers["x-repo-commit"]
    base=REPO+"/resolve/"+revision+"/"
    meta,_=get(base+"meta/episodes.jsonl",32_000_000)
    candidates=[r for r in (json.loads(line) for line in meta.splitlines()) if any(
        "lego" in t.lower() and "drawer" in t.lower() and "close" in t.lower() for t in r["tasks"])]
    # At most 8 same-workstation episodes, spread deterministically across the pool.
    selected=[candidates[round(i*(len(candidates)-1)/7)] for i in range(8)]
    plan=dict(revision=revision,matched=len(candidates),camera=CAM,selected=selected,
              selection="evenly spaced row positions by published episode index, labels only, before video or inference")
    write(HERE/"plan.json",plan)
    def inspect(row):
        idx=row["episode_index"]
        path=f"videos/chunk-{idx//1000:03d}/{CAM}/episode_{idx:06d}.mp4"
        raw,_=get(base+path)
        n,items=frames(raw,None)
        assert n==row["length"]
        img=Image.new("RGB",(320*4,204*2),"#eee")
        draw=ImageDraw.Draw(img)
        for i,(frame,im) in enumerate(items):
            x,y=i%4*320,i//4*204
            img.paste(im,(x,y)); draw.text((x+2,y+181),f"{idx} / frame {frame}",fill="black")
        img.save(HERE/f"review-{idx}.jpg",quality=94)
        return dict(episode=idx,path=path,source_sha256=sha(raw),length=n)
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(inspect,selected))
    write(HERE/"inspected.json",rows)
    print("Candidates",len(candidates),"reviewed",[(r["episode"],r["length"]) for r in rows])


if __name__=="__main__":
    probe()
