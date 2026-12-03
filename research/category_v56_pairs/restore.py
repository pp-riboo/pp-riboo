"""Restore only the frozen public inputs, checking both source and decoded output."""
import argparse
import tempfile
from pathlib import Path
from urllib.parse import quote
import cv2
from PIL import Image, ImageDraw
from verify import HERE,R,sha,read

def restore(one,rec):
    import hashlib
    from urllib.request import Request,urlopen
    url="https://huggingface.co/datasets/"+one["source"]+"/resolve/"+one["revision"]+"/"+quote(one["camera_file"],safe="/")
    with urlopen(Request(url,headers={"User-Agent":"LocalObjectPresenceResearch/1.0"}),timeout=40) as req:
        data=req.read(18*1024*1024+1)
    assert len(data)<=18*1024*1024 and hashlib.sha256(data).hexdigest()==one["video_sha256"]
    with tempfile.TemporaryDirectory(dir=HERE) as td:
        video=Path(td)/"source.mp4";video.write_bytes(data);cap=cv2.VideoCapture(str(video))
        for key in ("positive","negative"):
            cap.set(cv2.CAP_PROP_POS_FRAMES,one[key+"_frame"]);ok,frame=cap.read();assert ok
            im=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));im.thumbnail((800,640),Image.Resampling.LANCZOS)
            if one["privacy_mask"]:
                x,y,x1,y1=one["privacy_mask"]
                ImageDraw.Draw(im).rectangle((int(x*im.width),int(y*im.height),int(x1*im.width),int(y1*im.height)),fill=(48,48,48))
            generated=Path(td)/(key+".png")
            Image.frombytes("RGB",im.size,im.tobytes()).save(generated,optimize=False)
            assert sha(generated)==rec[key+"_sha256"]
            target=(R/rec[key]).resolve()
            assert target.is_relative_to(HERE/"photos")
            if not target.exists():target.write_bytes(generated.read_bytes())
            else:assert sha(target)==rec[key+"_sha256"]
        cap.release()
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("event",help="one anonymous event ID from manifest.json")
    args=parser.parse_args()
    rec=next(r for r in read(HERE/"manifest.json")["rows"] if r["id"]==args.event)
    source=next(r for r in read(HERE/"attribution.json") if r["id"]==args.event)
    restore(source,rec)
    print("Both original camera frames reproduced and verified.")
