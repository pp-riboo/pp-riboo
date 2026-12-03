"""Sample later positions to identify freely visible last bricks in the opaque bin task."""
import tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
from PIL import Image,ImageDraw
from acquire import STAGE,BASE,read,get,save

def extra(record):
    path=BASE+"/datasets/"+record["name"]+"/resolve/"+record["revision"]+"/"+record["camera_file"]
    data=get(path,18*1024*1024)
    import hashlib
    assert hashlib.sha256(data).hexdigest()==record["video_sha256"]
    with tempfile.TemporaryDirectory(dir=STAGE) as tmp:
        target=Path(tmp)/"clip.mp4";target.write_bytes(data);cap=cv2.VideoCapture(str(target))
        for idx,f in enumerate([.57,.61,.65,.69,.72,.75,.78,.81,.84,.87,.9],7):
            number=int(f*record["length"]);record["frames"].append(number)
            cap.set(cv2.CAP_PROP_POS_FRAMES,number);ok,img=cap.read();assert ok
            im=Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB));im.thumbnail((800,640))
            im.save(STAGE/f"{record['code']}-{idx}.png")
        cap.release()
    save(STAGE/(record["code"]+".json"),record)

def main():
    selected=[read(p) for p in sorted(STAGE.glob("s035c1e*.json"))]
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(extra,[r for r in selected if len(r["frames"])==7]))
    for off in range(0,len(selected),5):
        batch=selected[off:off+5]
        im=Image.new("RGB",(11*124,len(batch)*110),"white");d=ImageDraw.Draw(im)
        for j,r in enumerate(batch):
            for idx in range(7,18):
                x=(idx-7)*124;y=j*110
                with Image.open(STAGE/f"{r['code']}-{idx}.png") as pic:
                    pic.thumbnail((123,89));im.paste(pic,(x,y+15))
                d.text((x,y),r["code"]+"/"+str(idx),fill="black")
        im.save(STAGE/f"last-{off}.jpg",quality=93)
if __name__=="__main__":main()
