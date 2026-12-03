"""Export only visually confirmed drawer-removal endpoints, with the same redactions on both."""
import json
from PIL import Image, ImageDraw
from prepare import HERE, REPO, get, frames, write, sha

# Pixel rectangles are on the original 320 x 180 fixed-camera frames (xyxy).
# Small margins include the full brick visible on the contact sheet.
KEEP={
 3991:([72,128,101,147],[[151,26,229,114],[73,55,150,106]]),
 16321:([104,72,116,85],[[0,0,68,72],[131,16,214,88],[286,0,320,132],[205,31,286,88]]),
 49632:([134,103,153,117],[[0,0,139,23],[107,49,166,100],[169,27,246,110],[63,90,119,153]]),
 56617:([121,114,143,130],[[0,0,146,20],[91,47,155,109],[157,26,245,111],[54,94,107,157]]),
 91688:([160,96,179,110],[[0,43,141,136],[130,22,225,96]])}


def read(name):
    return json.loads((HERE/name).read_text("utf-8"))


def main():
    plan=read("plan.json")
    records=read("inspected.json")
    folder=HERE/"photos"
    folder.mkdir(exist_ok=True)
    output=[]
    credits=[]
    for row in records:
        ep=row["episode"]
        if ep not in KEEP:
            continue
        box,masks=KEEP[ep]
        uri=REPO+"/resolve/"+plan["revision"]+"/"+row["path"]
        raw,_=get(uri)
        assert sha(raw)==row["source_sha256"]
        length,items=frames(raw,[0,row["length"]-1])
        record=dict(id=f"droid-{ep}",group="droid/drawer_workbench",split="holdout",scope="whole",
                    positive_frame=0,negative_frame=length-1,negative_state="stowed_in_closed_opaque_drawer",
                    camera_confounds=["drawer state","robot arm configuration"], privacy_rectangles=masks)
        for field,(n,im) in zip(("positive","negative"),items):
            draw=ImageDraw.Draw(im)
            for x,y,r,b in masks:
                draw.rectangle([x,y,r-1,b-1],fill=(48,48,48))
            file=folder/f"{ep}-{field}.png"
            im.save(file)
            record[field]=file.relative_to(HERE.parent).as_posix()
            record[field+"_sha256"]=sha(file.read_bytes())
        norm=[v/(320 if i%2==0 else 180) for i,v in enumerate(box)]
        record.update(bbox=norm,negative_bbox=norm,area_fraction=(norm[2]-norm[0])*(norm[3]-norm[1]))
        output.append(record)
        credits.append(dict(id=record["id"],author="DROID Collaboration (Khazatsky et al., RSS 2024)",
                            source=uri,episode=ep,source_sha256=row["source_sha256"],
                            dataset_license="CC BY 4.0",conversion_license="Apache 2.0",
                            dataset="https://droid-dataset.github.io/",conversion=REPO))
    write(HERE/"manifest.json",dict(rows=output,selection_used_predictions=False,groups=1))
    write(HERE/"attribution.json",credits)
    write(HERE/"frozen.json",dict(files={n:sha((HERE/n).read_bytes()) for n in (
        "manifest.json","attribution.json","plan.json","inspected.json","freeze.py","prepare.py")},role="holdout"))
    print("Frozen",len(output),"paired clips with fixed camera")


if __name__=="__main__":
    main()
