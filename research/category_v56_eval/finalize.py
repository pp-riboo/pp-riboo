"""Seal reviewed input photos and category/region labels; no model outputs used."""
from collections import Counter
import hashlib
import random
import re
import shutil
from PIL import Image

from collect import HERE,R,TEMP,norm,previous,read,save

# Lists record visual inclusion, in priority order. One public creator per
# photograph, across classes. Other source members can be used only in training.
APPROVED={
    "stapler":[97958478,1245342,99832041,73585260,166029890,38635275,40873692,160075572,122260676,156009763,
               86695770,163765106,153470829,8715422,1922854,2192822,20889278,163770594,2502600,9937175,
               57000953,54698166,194590149,50574928,64007778],
    "sharpener":[39135091,17865142,10952179,145212069,74723025,178305550,63600469,75049276,104937804,91526626,
                 158395623,163256279,148538065,159574125,104623210,32128989,158179370,158395829,71051683,994611,3996034,2659321],
    "origami":[16848345,31737539,57082848,38072687,168458891,14384186,163065890,82531972,74563682,
               123988615,120125469,136884285,119140309,106206556,71379738,56698642,129231926,60115038],
}
# Pixel coordinates after the single explicit privacy crop below, otherwise in
# the full source rendition. All components of a separated set are enclosed.
LEGO={
  800000004:([274,357,318,395],True,True),
  800000011:([302,360,340,379],True,True),
  800000012:([356,312,396,335],True,True),
  800000016:([186,324,224,385],True,True),
  800000027:([434,40,466,106],True,True),
  800000028:([227,23,295,121],True,True),
  800000029:([224,256,258,275],True,True),
  50722067:([355,84,405,158],True,True),
  133643770:([223,230,319,299],True,True),
  129585733:([180,149,327,384],True,True),
  32431813:([136,74,342,185],True,True),
  43096514:([143,97,373,317],True,True),
  29241714:([160,76,404,250],True,True),
  95985221:([22,51,417,424],True,True),
  149664279:([147,104,346,213],False,True),
  195201000:([89,31,441,310],False,True),
  8854123:([78,104,356,507],False,True),
  75830668:([39,14,448,296],False,True),
  31493687:([148,99,384,273],False,True),
  173240938:([87,57,499,365],True,True),
  55106754:([77,181,238,460],True,False)
}
PRIVACY_CROPS={800000011:(0,0,355,420)}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def controls_overlap(row):
    controls=read(R/"category_v56_controls/attribution.json")
    numbers=set(re.findall(r"\d{6,}",row.get("title","")+" "+row.get("credit","")))
    names={norm(row["artist"])}
    if row["id"] in {163765106,148663315,163770594,97466768,82531972}:return True
    for credit in controls:
        if "flickr.com" not in credit.get("source_page",""):continue
        ident=credit["source_page"].rstrip("/").split("/")[-1]
        handles={norm(credit["author"]),norm(credit["author_profile"].rstrip("/").split("/")[-1])}
        if ident in numbers or handles.intersection(names):return True
    return False

def finalize():
    if (HERE/"frozen.json").exists():raise ValueError("Locked")
    candidates=read(TEMP/"catalog.json")+read(TEMP/"workbenches.json")
    by_id={r["id"]:r for r in candidates}
    oldids, oldsha, oldauthors=previous()
    authors=set()
    selected=[]
    for kind,options in {"lego":list(LEGO),**APPROVED}.items():
        n=0
        for photo_id in options:
            r=by_id[photo_id]
            author=norm(r["artist"])
            if author in authors or controls_overlap(r):continue
            assert r["kind"]==kind and str(photo_id) not in oldids and r.get("original_sha1","") not in oldsha and author not in oldauthors
            authors.add(author)
            selected.append(r)
            n+=1
            if kind!="lego" and n==16:break
    random.Random(568921).shuffle(selected)
    inputs,labels,credits,sources=[],[],[],[]
    (HERE/"images").mkdir(exist_ok=True)
    for num,r in enumerate(selected):
        photo_id=r["id"]
        kind=r["kind"]
        code=f"still-{num+1:03d}"
        dest=HERE/"images"/(code+".jpg")
        original=TEMP/(str(photo_id)+".jpg")
        if photo_id in PRIVACY_CROPS:
            with Image.open(original) as im:
                im.crop(PRIVACY_CROPS[photo_id]).save(dest,"JPEG",quality=93,subsampling=0)
        else:
            shutil.copyfile(original,dest)
        with Image.open(dest) as im:
            w,h=im.size
            assert im.mode=="RGB" and not im.getexif() and not im.info.get("icc_profile")
        inputs.append(dict(id=code,image=dest.relative_to(HERE).as_posix(),sha256=sha(dest)))
        label=kind if kind in ("origami","lego") else "other"
        robot=r.get("source_type")=="robot_video"
        family="robot-tabletop" if robot else "commons"
        entry=dict(id=code,label=label,kind=kind,group=family+"-"+hashlib.sha256(norm(r["artist"]).encode()).hexdigest()[:12],
                   source_family=family)
        if kind=="lego":
            bbox,clutter,single=LEGO[photo_id]
            x,y,X,Y=bbox
            assert 0<=x<X<=w and 0<=y<Y<=h,(photo_id,bbox,w,h)
            entry.update(bbox=[x/w,y/h,X/w,Y/h],area_fraction=(X-x)*(Y-y)/(w*h),clutter=clutter,single_target=single)
        labels.append(entry)
        credit=dict(id=code,title=r["title"],creator=r["artist"],source=r["source"],license=r["license"],license_url=r["license_url"])
        if robot:
            credit.update(revision=r["revision"],camera_file=r["camera_file"],frame_index=0,
                          changes="One real camera frame extracted, RGB resized and re-encoded without metadata.")
            if photo_id in PRIVACY_CROPS:
                credit["changes"]+=" Right edge containing a person removed, same input supplied to both models."
        else:
            credit.update(commons_id=photo_id,credit=r["credit"],original_sha1=r["original_sha1"],
                          changes="EXIF orientation applied, downscaled, stripped metadata, JPEG RGB re-encoding.")
        credits.append(credit)
        sources.append(r)
    for name,entries in (("inputs",inputs),("labels",labels),("attribution",credits),("sources",sources)):
        save(HERE/(name+".json"),entries)
    counts=Counter(r["kind"] for r in labels)
    strict=sum(1 for r in labels if r["kind"]=="lego" and r["clutter"] and r["single_target"] and r["area_fraction"]<=.1)
    lock=dict(counts=counts,groups=len(authors),small_clutter_single=strict,source_families=Counter(r["source_family"] for r in labels),
              files={n:sha(HERE/n) for n in ["inputs.json","labels.json","attribution.json","sources.json","finalize.py"]})
    save(HERE/"frozen.json",lock)
    print("Locked",dict(counts),"strict small",strict,sha(HERE/"frozen.json"))

if __name__=="__main__":
    finalize()
