"""Blind external size challenge from new RGB frames in the official evaluation split."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw

HERE=Path(__file__).resolve().parent
R=HERE.parent
sys.path.insert(0,str(R/"category_v55_pairs"))
from acquire import ranged


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prior_names():
    prior=set()
    for folder in R.glob("*/public/mobilebrick"):
        for path in folder.glob("test/*/image/*.jpg"):
            prior.add(path.relative_to(folder).as_posix())
    return prior


def main():
    assert not (HERE/"frozen.json").exists()
    (HERE/"staging").mkdir(exist_ok=True)
    (HERE/"photos").mkdir(exist_ok=True)
    source=read(R/"alignment_v19/source/mobilebrick-index.json")
    ix={x["name"]:x for x in source["rows"]}
    seen=prior_names()
    seen_groups={s.split("/image/")[0] for s in seen}
    train={r["group"] for r in read(R/"category_v54/manifest.json")["rows"] if r["source"]=="mobilebrick"}
    train.update(r["group"] for r in read(R/"category_v55_pairs/selection.json") if r["source"]=="mobilebrick")
    groups=defaultdict(list)
    for name in sorted(ix):
        if name.startswith("test/") and "/image/" in name and name.endswith(".jpg") and name not in seen:
            seq=name.split("/image/")[0]
            if "mobilebrick/"+seq not in train:
                groups[seq].append(name)
    candidates=[]
    for seq,members in sorted(groups.items()):
        for j in sorted({round((len(members)-1)*(x+.5)/8) for x in range(8)}):
            candidates.append(members[j])
    assert not seen.intersection(candidates)
    plan=dict(source=source["url"],used_old_rgb_names=len(seen),sequence_overlap_v54_v55=0,
              screened_official_test_scenes=len(groups),
              scenes_seen_in_earlier_alignment=sum(g in seen_groups for g in groups),
              member_list=candidates,
              selection="8 uniformly spaced unavailable RGB filenames per official test sequence. Choose the tightest projected GT rectangle <=20% of full frame, and optional second qualifying frame at least 40% of the original eligible frame span away. Privacy and uncertain labels only can exclude. Never see model output.")
    planpath=HERE/"selection.json"
    if planpath.exists():
        assert read(planpath)==plan
    else:
        write(planpath,plan)
    def geometry(name):
        mask_member=name.replace("/image/","/mask/").replace(".jpg",".png")
        raw=ranged(source["url"],ix[mask_member])
        with Image.open(io.BytesIO(raw)) as im:
            mask=im.convert("L")
            box=mask.getbbox()
            w,h=mask.size
            coverage=(w*h-mask.histogram()[0])/(w*h)
        if not box:
            return None
        x,y,X,Y=box
        return dict(member=name,source_group=name.split("/image/")[0],
                    bbox=[x/w,y/h,X/w,Y/h],area_fraction=(X-x)*(Y-y)/(w*h),
                    visible_fraction=coverage,mask_sha256=sha(raw),original_size=[w,h])
    geompath=HERE/"staging/geometry.json"
    if geompath.exists():
        rows=read(geompath)
    else:
        with ThreadPoolExecutor(max_workers=9) as pool:
            rows=[r for r in pool.map(geometry,candidates) if r]
        write(geompath,rows)
    keep=[]
    frame=lambda r:int(Path(r["member"]).stem)
    for seq, members in sorted(groups.items()):
        hits=sorted((r for r in rows if r["source_group"]==seq and r["area_fraction"]<=.20),
                    key=lambda r:(r["area_fraction"],r["member"]))
        if hits:
            best=hits[0]
            keep.append(best)
            min_gap=.4*(int(Path(members[-1]).stem)-int(Path(members[0]).stem))
            apart=next((r for r in hits[1:] if abs(frame(r)-frame(best))>=min_gap),None)
            if apart:
                keep.append(apart)
    def get(row):
        raw=ranged(source["url"],ix[row["member"]])
        ident="scene-"+sha(row["member"].encode())[:12]
        out=HERE/"photos"/(ident+".png")
        with Image.open(io.BytesIO(raw)) as im:
            assert list(im.size)==row["original_size"]
            im=im.convert("RGB")
            im.thumbnail((768,768),Image.Resampling.LANCZOS)
            Image.frombytes("RGB",im.size,im.tobytes()).save(out)
        return dict(row,id=ident,image=out.relative_to(HERE).as_posix(),
                    source_sha256=sha(raw),sha256=sha(out.read_bytes()))
    with ThreadPoolExecutor(max_workers=6) as pool:
        final=list(pool.map(get,keep))
    write(HERE/"staging/candidates.json",final)
    for start in range(0,len(final),12):
        canvas=Image.new("RGB",(1080,4*216),"white")
        draw=ImageDraw.Draw(canvas)
        for i,row in enumerate(final[start:start+12]):
            with Image.open(HERE/row["image"]) as im:
                im.thumbnail((264,185))
                x,y=i%4*270,i//4*216
                canvas.paste(im,(x,y))
                draw.text((x,y+188),f"{start+i:02d}  bbox={row['area_fraction']:.3f}",fill="black")
        canvas.save(HERE/"staging"/f"inspect-{start//12:02d}.jpg",quality=92)
    print("Size-eligible RGB frames",len(final),"scenes",len({r["source_group"] for r in final}),flush=True)


if __name__=="__main__":
    main()
