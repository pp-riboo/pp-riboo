"""Lock reviewed real-camera category photographs and hand-marked LEGO regions."""
import argparse
from collections import Counter
from hashlib import sha256
import random
from shutil import copyfile
from PIL import Image, ImageDraw
from collect import HERE, STAGING, normalized, previous, read, save

PAPER = [72799935,4612102,78320644,3601964,97059640,8155834,67819199,178884908,202066278,
         6418556,32300948,123091183,24661273,19104647,59347572,167059502,54977364,129573626]
OTHER = [8141312,203720779,22088769,111602651,72668280,154415403,24332804,6341850,158395662,
         181881995,94546437,113741421,42879559,17880764,15882317,30640810,21983460,121526961,31651156,19429272]
# Full-image pixel boxes include all visible LEGO when multiple separated
# pieces occur. Fields: box, contextual clutter, single target, physical scene.
LEGO = {
    700000003: ([480,260,538,323],True,True,"single brick beside storage bin"),
    700000004: ([254,106,369,231],True,False,"two bricks above a printed grid"),
    700000005: ([228,134,317,252],True,False,"loose brick and other bricks in a bin"),
    700000006: ([275,202,294,229],True,True,"single brick beside robot and bin"),
    700000010: ([433,253,490,287],True,True,"single brick beside robot and clear bin"),
    700000012: ([249,255,290,286],True,True,"single brick on desk beside power strip, robot and plate"),
    700000013: ([88,146,318,227],True,False,"assembled block and studded robot fixture"),
    700000019: ([228,0,311,89],True,True,"underside of one brick beside robot gripper"),
    700000025: ([188,235,229,276],True,True,"one minifigure among other toy objects"),
    196983217: ([123,175,212,316],True,True,"assembled globe among maps and books"),
    81366415: ([191,217,221,264],True,True,"one minifigure in fallen foliage"),
    192968126: ([242,150,292,235],True,True,"one minifigure in an outdoor practical-effects photograph"),
    135264902: ([93,154,456,386],True,True,"rover model on base with background placard"),
    21849213: ([19,141,317,466],True,True,"robot beside monitor, bag and cables"),
    121295466: ([46,91,449,237],True,True,"vehicle model in exhibition interior"),
    83217964: ([86,0,290,328],True,True,"motorcycle model on floor with cabinet behind"),
    57414926: ([59,124,494,263],True,True,"building model on floor in front of cabinet"),
    3494929: ([108,37,378,298],False,True,"robot on wood floor"),
    7372463: ([4,48,491,329],True,True,"viaduct and train model on shelving unit"),
    46772790: ([4,33,448,300],True,True,"cargo plane model on desk with fan, book and pens"),
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rows():
    return [(p,"origami") for p in PAPER] + [(p,"other") for p in OTHER] + [(p,"lego") for p in LEGO]


def preview():
    for label in ("origami","other","lego"):
        group=[p for p,k in rows() if k==label]
        for start in range(0,len(group),8):
            batch=group[start:start+8]
            canvas=Image.new("RGB",(1000,265*((len(batch)+3)//4)),"white")
            draw=ImageDraw.Draw(canvas)
            for j,p in enumerate(batch):
                with Image.open(STAGING/f"{p}.jpg") as im:
                    image=im.copy()
                if p in LEGO:
                    ImageDraw.Draw(image).rectangle(LEGO[p][0],outline="lime",width=2)
                image.thumbnail((247,240))
                x,y=j%4*250,j//4*265
                canvas.paste(image,(x,y))
                draw.text((x,y+242),str(p),fill="black")
            canvas.save(STAGING/f"qa-{label}-{start//8}.jpg")


def main():
    if (HERE/"frozen.json").exists():
        raise ValueError("Independent sample is already locked")
    all_rows=read(STAGING/"catalog.json")+read(STAGING/"robots.json")
    by_id={r["id"]:r for r in all_rows}
    prev_ids,prev_hashes,prev_authors=previous()
    shortlist=set(read(HERE.parent/"category_v54_external"/"shortlist.json"))
    selected=rows()
    random.Random(550783).shuffle(selected)
    inputs,labels,sources,credits=[],[],[],[]
    creators=set()
    (HERE/"images").mkdir(exist_ok=True)
    for n,(p,label) in enumerate(selected,1):
        original=by_id[p]
        author=normalized(original["artist"])
        assert author and author not in creators and author not in prev_authors, p
        assert str(p) not in prev_ids and p not in shortlist
        creators.add(author)
        is_robot=original.get("source_type")=="robot_video"
        if not is_robot:
            assert original["original_sha1"] not in prev_hashes
        assert original["label"]==label
        iid=f"scene-{n:03d}"
        img=HERE/"images"/f"{iid}.jpg"
        source_image=STAGING/f"{p}.jpg"
        if p==700000006:
            with Image.open(source_image) as im:
                im.paste((0,0,0),(415,0,560,18))
                im.save(img,quality=93,subsampling=0)
        else:
            copyfile(source_image,img)
        inputs.append(dict(id=iid,image=img.relative_to(HERE).as_posix(),sha256=digest(img)))
        entry=dict(id=iid,label=label,source_group="author-"+sha256(author.encode()).hexdigest()[:12],
                   source_family="robot-tabletop" if is_robot else "commons")
        if p in LEGO:
            box,clutter,single,scene=LEGO[p]
            with Image.open(img) as im:
                w,h=im.size
            x,y,X,Y=box
            assert 0<=x<X<=w and 0<=y<Y<=h,(p,box,w,h)
            entry.update(bbox=[x/w,y/h,X/w,Y/h],area_fraction=(X-x)*(Y-y)/(w*h),clutter=clutter,
                         single_target=single,scene=scene)
        labels.append(entry)
        # Public photographer or lab credit is kept out of image and label inputs.
        changes="Oriented/resized, saved as RGB JPEG without metadata."
        if is_robot:
            changes="First real-camera frame extracted, resized, saved as RGB JPEG without metadata."
        if p==700000006:
            changes+=" Embedded date/time covered."
        credit=dict(id=iid,title=original["title"],creator=original["artist"],source=original["source"],
                    license=original["license"],license_url=original["license_url"],changes=changes)
        if is_robot:
            credit.update(revision=original["revision"],camera_file=original["camera_file"],frame_index=0)
        else:
            credit.update(commons_id=p,original_sha1=original["original_sha1"],credit=original["credit"])
        credits.append(credit)
        sources.append(original)
    for name,obj in (("inputs",inputs),("labels",labels),("attribution",credits),("sources",sources)):
        save(HERE/f"{name}.json",obj)
    strict=[r for r in labels if r.get("single_target") and r["clutter"]]
    lock=dict(counts=dict(Counter(r["label"] for r in labels)), source_groups=len(creators),
              source_families=dict(Counter(r["source_family"] for r in labels)),
              strict_small_under_10pct=sum(r["area_fraction"]<.1 for r in strict),
              strict_small_under_20pct=sum(r["area_fraction"]<.2 for r in strict),
              use="Fresh holdout only. No image content, labels or region data fed to training/inference.",
              previous_project_wikimedia_overlap=dict(v54_external_or_v52_id=0, exact_original_sha1=0, normalized_creator=0,
                  v54_candidate_page_ids=0),
              files={n:digest(HERE/n) for n in ("inputs.json","labels.json","attribution.json","sources.json","finalize.py")})
    save(HERE/"frozen.json",lock)
    print(lock["counts"],lock["strict_small_under_10pct"],lock["strict_small_under_20pct"],digest(HERE/"frozen.json"))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--preview",action="store_true")
    main() if not parser.parse_args().preview else preview()
