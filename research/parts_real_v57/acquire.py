"""Select real MOST photos by whole recording session before training. Only retain part crops."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import zlib
from PIL import Image,ImageOps

HERE=Path(__file__).resolve().parent
R=HERE.parent
spec=importlib.util.spec_from_file_location("public_most",R/"parts_v47/acquire.py")
archive=importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)
IDS=("2445","3023","3832","4282","3034","3795","3020","4477","60479","3710","3031","3021","3022","3069b","3001","3003")
CATALOG=IDS+("3010",)
REJECT_TRAIN=("2431","3004","3010","3039","3040b","3062b","3070b","3460")
REJECT_DEV=("3032","3666","3665","3009")
REJECT_TEST=("3002","3623","3024","2420")

def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_text("utf-8"))
def write(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding="utf-8")
def order(row):return sha(("v57_session_locked/"+row["name"]).encode())

def select():
    old45=read(R/"truck_part_lookup/manifest.json")
    old_groups={r["source_group"] for r in old45 if r["role"]=="evaluation"}
    prev=[r for fn in [R/"parts_v47/manifest.json",R/"parts_transfer_v54/additional.json",
          *(R/"v52_parts"/f"additional-{s}.json" for s in ("train","dev","test"))] for r in read(fn)]
    old_test_groups={r["source_group"] for r in prev if r["domain"]=="photo" and r["split"]!="train"}
    old_all={r["source_group"] for r in prev if r["domain"]=="photo"}
    archive.write=lambda *_:None
    rows=defaultdict(lambda:defaultdict(list))
    for r in archive.directory():
        dom,p,_=r["name"].split("/")
        if p in IDS+REJECT_TRAIN+REJECT_DEV+REJECT_TEST and r["compressed"]<450000:
            rows[p][dom].append(r)
    result=[]
    for p in IDS+REJECT_TRAIN+REJECT_DEV+REJECT_TEST:
        renders=rows[p]["renders"]
        if p in IDS:
            groups=set()
            for r in sorted(renders,key=order):
                group,origin=archive.group(r)
                if group in groups:continue
                groups.add(group)
                result.append(dict(r,role="cad",part=p,group=group,session=group,origin=origin))
                if len(groups)==36:break
        # All crops of the same original photo and proximal shutter times form a session.
        by_time=defaultdict(list)
        for r in rows[p]["photos"]:
            _,origin=archive.group(r)
            if origin[6:].isdigit():by_time[int(origin[6:])].append(r)
        sessions=[]
        for t in sorted(by_time):
            if not sessions or t-sessions[-1][-1]>120000:sessions.append([])
            sessions[-1].append(t)
        for si,times in enumerate(sessions):
            seen={f"photo:{t//30000}" for t in times}
            if p in REJECT_TRAIN:role="train"
            elif p in REJECT_DEV:role="dev"
            elif p in REJECT_TEST:role="test"
            elif seen & old_groups:role="reserved"
            elif p in ("3021","3069b") and si==len(sessions)-1:role="dev"
            elif p in ("3022","3001","3003") and si==len(sessions)-1:role="test"
            elif p=="3003" and si==1:role="dev"
            else:role="train"
            if role=="reserved":continue
            choices=[]
            for t in times:
                group=f"photo:{t//30000}"
                if group in old_groups or (role=="train" and group in old_test_groups):continue
                r=min(by_time[t],key=order)
                choices.append(dict(r,part=p,group=group,origin=f"photo:{t}",session=f"{p}:{times[0]}",role=role,
                                    baseline_exposure=group in old_all))
            result.extend(sorted(choices,key=order)[:(20 if p in IDS else 9)])
    for row in result:
        if row["group"] in old_groups:raise ValueError("old evaluation group")
    coll=defaultdict(set)
    for row in result:
        if row["role"]!="cad":coll[row["group"]].add(row["role"])
    result=[r for r in result if r["role"]=="cad" or len(coll[r["group"]])==1]
    assert all(sum(r["role"]=="cad" and r["part"]==p for r in result)==36 for p in IDS)
    write(HERE/"selection.json",result)
    print(Counter(r["role"] for r in result))

def receive(rows,output_name="acquired.json"):
    """Combine adjacent local ZIP records. Validate filename, length and CRC individually."""
    jobs=[]
    for row in sorted(rows,key=lambda r:r["local_offset"]):
        begin=row["local_offset"]
        end=begin+30+len(row["name"].encode())+256+row["compressed"]
        if jobs and begin-jobs[-1][1]<80000 and end-jobs[-1][0]<1500000:
            jobs[-1][1]=max(end,jobs[-1][1])
            jobs[-1][2].append(row)
        else:jobs.append([begin,end,[row]])
    def download(job):
        begin,end,items=job
        output=[]
        for r in items:
            path=HERE/"images"/(sha(r["name"].encode())[:24]+".png")
            if not path.exists():break
        else:path=None
        raw=archive.portion(begin,end-begin) if path else None
        for r in items:
            path=HERE/"images"/(sha(r["name"].encode())[:24]+".png")
            if not path.exists():
                i=r["local_offset"]-begin
                assert raw[i:i+4]==b"PK\x03\x04"
                n,e=struct.unpack_from("<HH",raw,i+26)
                assert raw[i+30:i+30+n].decode()==r["name"]
                start=i+30+n+e
                blob=raw[start:start+r["compressed"]]
                content=zlib.decompress(blob,-15) if r["method"]==8 else blob
                assert len(content)==r["uncompressed"] and zlib.crc32(content)&0xffffffff==r["crc32"]
                with Image.open(BytesIO(content)) as im:
                    rgb=ImageOps.exif_transpose(im).convert("RGB")
                    Image.frombytes("RGB",rgb.size,rgb.tobytes()).save(path)
            output.append(dict(part_id=r["part"],role=r["role"],source_group=r["group"],session=r["session"],
                              original=r["origin"],source_member=r["name"],root=HERE.name,path=path.relative_to(HERE).as_posix(),
                              baseline_exposure=r.get("baseline_exposure",False),sha256=sha(path.read_bytes())))
        return output
    (HERE/"images").mkdir(exist_ok=True)
    archive.portion(jobs[0][0],30)
    with ThreadPoolExecutor(2) as pool:
        result=[r for batch in pool.map(download,jobs) for r in batch]
    write(HERE/output_name,result)
    print("Retrieved",len(result),"rows",len(jobs),"range requests")

if __name__=="__main__":
    import sys
    if not (HERE/"selection.json").is_file():select()
    if sys.argv[1:]==["fetch"] and not (HERE/"acquired.json").exists():receive(read(HERE/"selection.json"))
    if sys.argv[1:]==["supplement"] and not (HERE/"acquired-3010.json").exists():
        # 3010 was selected from the official instructions before any model training
        # or scoring. Its real training photos are already in the first download.
        archive.write=lambda *_:None
        directory=archive.directory()
        pool=sorted((r for r in directory if r["name"].startswith("renders/3010/")),key=order)
        used=set()
        extras=[]
        for row in pool:
            group,origin=archive.group(row)
            if group in used:continue
            used.add(group)
            extras.append(dict(row,part="3010",role="cad",origin=origin,group=group,session=group))
            if len(extras)==36:break
        old_photos=[r for r in read(R/"truck_part_lookup/manifest.json") if r["role"]=="evaluation"]
        all_prior=[r for fn in [R/"parts_v47/manifest.json",R/"parts_transfer_v54/additional.json",
            *(R/"v52_parts"/f"additional-{s}.json" for s in ("train","dev","test"))] for r in read(fn) if r["domain"]=="photo"]
        old_names={r["source_member"] for r in old_photos+all_prior}
        old_groups={r["source_group"] for r in old_photos}
        prior_groups={r["source_group"] for r in all_prior}
        for p in ("3023","3710","3795","3020","3031","60479"):
            old_times=[int(r["source_group"][6:])*30000 for r in old_photos if r["part_id"]==p]
            pool=sorted((r for r in directory if r["name"].startswith("photos/"+p+"/")),key=order)
            times=set()
            for row in pool:
                group,origin=archive.group(row)
                if (group in old_groups or row["name"] in old_names or origin in times
                        or not any(abs(int(origin[6:])-t)<120000 for t in old_times)):
                    continue
                extras.append(dict(row,part=p,role="additional",origin=origin,group=group,session=f"{p}:reserved-day",
                                   baseline_exposure=group in prior_groups))
                times.add(origin)
                if len(times)==10:break
        write(HERE/"selection-3010.json",extras)
        receive(extras,"acquired-3010.json")
