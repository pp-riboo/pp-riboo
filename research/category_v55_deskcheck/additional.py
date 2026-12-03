"""Supplement the two IMG-camera days with independently grouped original IDs."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import io
import re
from PIL import Image

from acquire import HERE, R, base


def stamp(milliseconds):
    return datetime.fromtimestamp(int(milliseconds)/1000,tz=timezone.utc).strftime("%Y%m%d")


def main():
    if (HERE/"frozen.json").exists():
        raise SystemExit("Already frozen")
    idx={r["name"]:r for r in base.read(R/"real_v51_data/inventory.json")}
    prior_manifest=base.read(R/"category_v54/manifest.json")["rows"]
    prior_catalogue={r["path"] for r in prior_manifest if r["source"]=="most"}
    catalog=base.read(R/"parts_v47/manifest.json")
    prior_days={stamp(re.search(r"_(\d{13})\.",r["source_member"])[1]) for r in catalog
                if "parts_v47/"+r["path"] in prior_catalogue}
    other_days={r["group"].split("/")[-1] for r in base.read(R/"category_v55_pairs/manifest.json")["rows"]}
    eligible={"20201221","20201225","20201226"}
    assert not eligible.intersection(prior_days|other_days)
    by=defaultdict(dict)
    for name in idx:
        m=re.fullmatch(r"photos/(\d+)/\d+_[A-Za-z0-9]+_original_(\d{13})\.jpg",name,re.I)
        if not m or idx[name]["compressed"]>4_500_000 or name[:-4]+".xml" not in idx:
            continue
        day,sec=stamp(m[2]),int(m[2])//1000
        if day not in eligible: continue
        key=(day,int(m[1])==1)
        window=sec//30
        if window not in by[key] or base.order(name)<base.order(by[key][window]):
            by[key][window]=name
    rows=[]
    for (day,single),table in sorted(by.items()):
        windows=sorted(table)
        cap=min(16,len(windows))
        for j in range(cap):
            name=table[windows[round(j*(len(windows)-1)/max(1,cap-1))]]
            rows.append(dict(id=str(1000+len(rows)).zfill(4),source="most_household",split="external",
                             group="most_household/"+day,member=name,annotation=name[:-4]+".xml"))
    rule=dict(model_lock=base.sha((R/"category_v55/frozen.json").read_bytes()),prior_catalogue_days=sorted(prior_days),
              novel_public_original_timestamp_days=sorted(eligible),row_count=len(rows),rows=rows,
              reason="The IMG camera days mainly contain plain surfaces. Explore independently identified original file groups from the official photos folder before model scoring. One per 30s and separated by single/multiple strata. Same visual, size and privacy rules as first pass. Check any original EXIF capture date agrees with archive block, no original EXIF or identifying data persisted. Filename timestamp is only a provenance proxy when no EXIF exists.")
    file=HERE/"additional-selection.json"
    if file.exists(): assert base.read(file)==rule
    else: base.write(file,rule)
    date_by_member={}
    original_ranged=base.ranged
    def ranges(url,row):
        content=original_ranged(url,row)
        if row["name"].lower().endswith(".jpg"):
            with Image.open(io.BytesIO(content)) as image:
                exif=image.getexif()
                date=exif.get_ifd(0x8769).get(36867) or exif.get(306)
                date_by_member[row["name"]]=date[:10].replace(":","") if isinstance(date,str) else None
        return content
    base.ranged=ranges
    print("Additional planned",len(rows),flush=True)
    def frame(row):
        item=base.get(row,{"most_household":idx},{"most_household":base.MOST})
        if row["member"] in date_by_member:
            item["public_capture_date_if_available"]=date_by_member[row["member"]]
            base.write(HERE/"staging"/(row["id"]+".json"),item)
        return item
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(frame,r) for r in rows]
        all_rows=[]
        for i,job in enumerate(as_completed(jobs),1):
            all_rows.append(job.result())
            if i%15==0: print("Additional",i,flush=True)
    all_rows=[base.read(p) for p in sorted((HERE/"staging").glob("*.json"))]
    base.sheets([r for r in all_rows if "excluded" not in r])


if __name__=="__main__":
    main()
