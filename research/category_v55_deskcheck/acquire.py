"""Holdout acquisition after model freeze. No predictions are used."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from collections import defaultdict
import hashlib
import importlib.util
import json
import re


HERE=Path(__file__).resolve().parent
R=HERE.parent
spec=importlib.util.spec_from_file_location("public_pairs",R/"category_v55_pairs/acquire.py")
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
base.HERE=HERE
base.DEST=HERE/"photos"


def main():
    if (HERE/"frozen.json").exists():
        raise SystemExit("Already frozen")
    for sub in ("photos","staging"):
        (HERE/sub).mkdir(exist_ok=True)
    inventory=base.read(R/"real_v51_data/inventory.json")
    index={r["name"]:r for r in inventory}
    old=base.read(R/"real_v51_data/sample-selection.json")["filenames"]
    dates=set(base.read(R/"real_v51_data/split-lock.json")["holdout_days"])
    assert not any(row["group"].split("/")[-1] in dates for row in base.read(R/"category_v55_pairs/manifest.json")["rows"])
    def dayclock(name):
        m=re.fullmatch(r"photos/\d+/IMG_(\d{8})_(\d{6})\.jpg",name,re.I)
        if m:
            clock=datetime.strptime(m[2],"%H%M%S")
            return m[1],(clock.hour*60+clock.minute)*60+clock.second
    prior_members=[dayclock(n) for n in old if dayclock(n)]
    partition=defaultdict(list)
    for name,row in index.items():
        parsed=dayclock(name)
        if not parsed or parsed[0] not in dates or row["compressed"]>4_500_000:
            continue
        day,second=parsed
        if name in old or any(day==p and abs(second-s)<=45 for p,s in prior_members):
            continue
        ann=Path(name).with_suffix(".xml").as_posix()
        if ann not in index:
            continue
        partition[(day,int(name.split("/")[1])==1)].append((second,name,ann))
    selected=[]
    for (day,single),group in sorted(partition.items()):
        # Evenly sample distinct time intervals, then one entry per interval.
        # This reduces bursts of consecutive shots with the same arrangement.
        windows=defaultdict(list)
        for second,name,ann in group:
            windows[second//12].append((name,ann))
        times=sorted(windows)
        cap=min(32,len(times))
        keys=sorted({times[round(j*(len(times)-1)/max(1,cap-1))] for j in range(cap)})
        for key in keys:
            name,ann=min(windows[key],key=lambda item:base.order(item[0]))
            selected.append(dict(source="most_household",split="external",group="most_household/"+day,
                                 member=name,annotation=ann))
    for i,row in enumerate(selected):
        row["id"]=f"{i:04}"
    plan=dict(source_doi="10.34808/anq4-rn44",model_lock=base.sha((R/"category_v55/frozen.json").read_bytes()),
              intended="supplemental same-source different capture dates, LEGO positives only",
              rules="Previously reserved camera dates; no old chosen frame or frame within 45s of it. Balance single/multiple strata and spread in time. After acquisition require visible small LEGO plus clearly identifiable household item other than a plain surface, printed pattern, or another LEGO. Largest annotated box <= 10% of image. Exclude private details, ambiguous/missing boxes, duplicates within set or to training. At most 25 selected with deterministic day/single strata. No model outputs.",
              rows=selected)
    dest=HERE/"selection.json"
    if dest.exists(): assert base.read(dest)==plan
    else: base.write(dest,plan)
    print("Planned",len(selected),"published household images",flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(base.get,r,{"most_household":index},{"most_household":base.MOST}) for r in selected]
        rows=[]
        for i,future in enumerate(as_completed(jobs),1):
            rows.append(future.result())
            if i%20==0: print("Fetched",i,flush=True)
    base.sheets(sorted((r for r in rows if "excluded" not in r),key=lambda r:r["id"]))


if __name__=="__main__":
    main()
