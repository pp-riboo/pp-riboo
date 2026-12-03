"""Inspect time-indexed original fixed camera of the recorded physical DUPLO cell."""
import io
import sys
from concurrent.futures import ThreadPoolExecutor
import tempfile
import hashlib
import cv2
from PIL import Image
from acquire import STAGE,R,BASE,get,read,save,sheets
sys.path.insert(0,str(R/".deps"))
import pyarrow.parquet as pq

def main():
    cam="top" if "--top" in sys.argv else "inspect"
    catalog=next(r for r in read(STAGE/"inspection.json") if r["name"].endswith("campaign1"))
    root=BASE+"/datasets/"+catalog["name"]+"/resolve/"+catalog["sha"]+"/"
    readme=get(root+"README.md",300000).decode("utf8",errors="replace")
    print(readme[:2500],flush=True)
    path=next(p for p in catalog["list"] if p.startswith("duplo_pick/") and p.endswith(".parquet"))
    meta=pq.read_table(io.BytesIO(get(root+path,7000000))).to_pylist()
    head="videos/observation.images."+cam+"/"
    allrows=[r for r in meta if head+"file_index" in r]
    print("metadata",len(allrows),list(meta[0])[:50],flush=True)
    byfile={}
    for r in allrows:
        byfile.setdefault(r[head+"file_index"],[]).append(r)
    def download(index):
        rows=byfile[index];video=f"duplo_pick/videos/observation.images.{cam}/chunk-000/file-{index:03d}.mp4"
        data=get(root+video,190*1024*1024)
        clip_hash=hashlib.sha256(data).hexdigest()
        ids=[]
        with tempfile.TemporaryDirectory(dir=STAGE) as tmp:
            from pathlib import Path
            target=Path(tmp)/"clip.mp4";target.write_bytes(data);cap=cv2.VideoCapture(str(target));fps=cap.get(cv2.CAP_PROP_FPS)
            for row in rows[::max(1,len(rows)//5)][:5]:
                ep=row["episode_index"]; code=f"s043c{int(cam=='top')}e{ep:03d}"
                a=round(row[head+"from_timestamp"]*fps);b=round(row[head+"to_timestamp"]*fps)
                frames=[min(b-1,a+int((b-a)*f)) for f in [.03,.20,.36,.51,.66,.83,.96]]
                for j,t in enumerate(frames):
                    cap.set(cv2.CAP_PROP_POS_FRAMES,t)
                    ok,img=cap.read()
                    if not ok: raise ValueError("camera frame decode failed")
                    im=Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB));im.thumbnail((800,640))
                    im.save(STAGE/f"{code}-{j}.png")
                save(STAGE/(code+".json"),dict(code=code,name=catalog["name"],revision=catalog["sha"],license=catalog["license"],
                    camera_file=video,frames=frames,episode_index=ep,episode_start_frame=a,episode_end_frame=b,
                    length=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),fps=fps,video_sha256=clip_hash,task=str(row.get("tasks","real DUPLO pick"))))
                ids.append(code)
            cap.release()
        return ids
    jobs=sorted(byfile)[:2]
    with ThreadPoolExecutor(max_workers=2) as ex:
        ids=[x for g in ex.map(download,jobs) for x in g]
    sheets(ids,cam+"-camera"); print("decoded",len(ids),flush=True)

if __name__=="__main__":main()
