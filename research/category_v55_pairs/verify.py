"""Validate the frozen reviewed image/box pairs, original provenance and split."""
import sys
from PIL import Image, ImageDraw

from acquire import HERE, R, read, sha, write
from finalize import image_stats, phash


def main():
    v=read(HERE/"manifest.json")
    rows=v["rows"]
    plan=read(HERE/"selection.json")
    assert sha((HERE/"selection.json").read_bytes())==v["selection_sha256"]
    assert sha((HERE/"review.json").read_bytes())==v["visual_review_sha256"]
    assert {p["id"] for p in plan}=={r["id"] for r in rows}|set(v["excluded"])
    assert len(rows)==len({r["source_sha256"] for r in rows})==len({r["pixel_sha256"] for r in rows})
    assert {p.stem for p in (HERE/"photos").glob("*.png")}=={r["id"] for r in rows}
    assert image_stats(rows)==v["counts"]
    groups, known = {}, {r["sequence"]:r["split"] for r in read(R/"alignment_v24/source/real-records.json")}
    previous_members = set(read(R/"real_v51_data/sample-selection.json")["filenames"])
    previous_holdout = set(read(R/"real_v51_data/split-lock.json")["holdout_days"])
    mobile_caches = [R/(f"alignment_v{i}/public/mobilebrick") for i in (19,20,21,22)]
    for r in rows:
        assert groups.setdefault(r["group"],r["split"])==r["split"]
        assert all(0<=x<X<=1 and 0<=y<Y<=1 for x,y,X,Y in r["boxes"])
        assert r["bbox"] in r["boxes"]
        assert 0<r["bbox_area"]<=1
        if r["source"]=="mobilebrick":
            assert all(not (cache/r["member"]).exists() for cache in mobile_caches)
            assert known[r["group"].removeprefix("mobilebrick/")]==r["split"]
        else:
            assert r["member"] not in previous_members
            assert r["group"].split("/")[-1] not in previous_holdout
        path=R/r["path"]
        assert sha(path.read_bytes())==r["sha256"]
        with Image.open(path) as image:
            assert image.mode=="RGB" and not image.info and not image.getexif()
            assert sha(image.tobytes())==r["pixel_sha256"] and list(image.size)==r["size"]
    print("Verified",len(rows),"unique public training/development-side acquisitions,",
          sum(len(r["boxes"]) for r in rows),"boxes. Checked image hashes, groups, metadata and source roles.")


def preview():
    # Examples are all CC BY 4.0 from the MOST household source.
    examples=["0161","0164","0165","0167","0171","0186","0190","0207"]
    rows={r["id"]:r for r in read(HERE/"manifest.json")["rows"]}
    canvas=Image.new("RGB",(984,460),"white")
    draw=ImageDraw.Draw(canvas)
    for i,key in enumerate(examples):
        r=rows[key]
        with Image.open(R/r["path"]) as image:
            image.thumbnail((242,205),Image.Resampling.LANCZOS)
            x=i%4*246+(242-image.width)//2
            y=i//4*230
            canvas.paste(image,(x,y))
            for a,b,c,d in r["boxes"]:
                draw.rectangle((x+a*image.width,y+b*image.height,x+c*image.width,y+d*image.height),outline="#4EFE76",width=2)
        draw.text((i%4*246+68,y+208),f"MOST {key} / {r['split']}",fill="black")
    canvas.save(HERE/"reviewed-scenes.jpg",quality=90)


def audit_prior():
    old=read(R/"category_v54/manifest.json")["rows"]
    new=read(HERE/"manifest.json")["rows"]
    signatures={"train": [],"dev":[]}
    for row in old:
        with Image.open(R/row["path"]) as image:
            image.draft("RGB",(128,128))
            signatures[row["split"]].append(phash(image))
    matches=[]
    for row in new:
        opposite="dev" if row["split"]=="train" else "train"
        h=int(row["phash"],16)
        if any((h^s).bit_count()<=3 for s in signatures[opposite]):
            matches.append(row["id"])
    result=dict(previous_v54_train_dev_images=len(old),new_train_dev_images=len(new),
                method="whole-frame perceptual hash, 63 bits, cross-role distance <=3",
                matches=matches,evaluation_inputs_opened=False)
    dest=HERE/"prior-split-audit.json"
    if dest.exists():
        assert read(dest)==result
    else:
        write(dest,result)
    print("Cross-role matches with previous v54 manifest:",len(matches))


if __name__=="__main__":
    main()
    preview()
    if "--audit-prior" in sys.argv:
        audit_prior()
