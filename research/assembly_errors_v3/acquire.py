"""Bounded official TAR Range retrieval; all original project assets are read only."""
from pathlib import Path
from collections import defaultdict, Counter
import hashlib
import json
import re
import tarfile
import urllib.request
from PIL import Image
import io

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/"assembly_errors"
SIZES={"train.tar":9655879680,"val.tar":4592240640,"test.tar":11199733760}
BUDGET=1_000_000_000
WINDOW=2*1024*1024
PEOPLE={"02","03","08","17","19","24"}


def dump(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def dhash(image):
    values=list(image.convert("L").resize((9,8)).get_flattened_data());result=0
    for y in range(8):
        for x in range(8):result=(result<<1)|(values[y*9+x]>values[y*9+x+1])
    return result


def headers(data,start,archive,cache):
    found=[]
    for offset in range(0,len(data)-512,512):
        block=data[offset:offset+512]
        if b"/images/" not in block[:100]:continue
        try:info=tarfile.TarInfo.frombuf(block,"utf-8","strict")
        except (tarfile.InvalidHeaderError,ValueError,UnicodeError):continue
        name=Path(info.name).name
        if not info.isfile() or not re.fullmatch(r"\d{8}\.jpg",name):continue
        found.append({"archive":archive,"number":int(name[:-4]),"filename":name,"original_file":info.name,
                      "offset":start+offset+512,"size":info.size,"cache":str(cache),"cache_start":start})
    return found


class Retriever:
    def __init__(self):
        self.folder=ROOT/"acquisition";self.folder.mkdir(exist_ok=True)
        self.links=json.loads((OLD/"download-links.json").read_text())
        self.index=defaultdict(dict);self.receipts=[];self.bytes=0
        receipt=self.folder/"network-receipts.json"
        if receipt.exists():
            self.receipts=json.loads(receipt.read_text());self.bytes=sum(r["bytes"] for r in self.receipts)
        for folder in (OLD/"ranges",self.folder/"ranges"):
            if not folder.exists():continue
            for path in sorted(folder.glob("*.bin")):
                match=re.fullmatch(r"(train|val|test)\.tar-(\d+)\.bin",path.name)
                if not match:continue
                archive=match[1]+".tar";start=int(match[2])
                for item in headers(path.read_bytes(),start,archive,path):self.index[archive][item["number"]]=item
        print("cached source headers",{k:len(v) for k,v in self.index.items()},flush=True)

    def fetch(self,archive,start,length=WINDOW):
        start=max(0,min(SIZES[archive]-length,int(start)//512*512));end=min(SIZES[archive]-1,start+length-1)
        folder=self.folder/"ranges";folder.mkdir(exist_ok=True)
        path=folder/f"{archive}-{start}.bin"
        if path.exists():data=path.read_bytes()
        else:
            if self.bytes+end-start+1>BUDGET:raise ValueError("Additional network budget exhausted")
            request=urllib.request.Request(self.links[archive],headers={"User-Agent":"Yaneodo-research/1.0","Range":f"bytes={start}-{end}"})
            with urllib.request.urlopen(request,timeout=90) as response:
                if response.status!=206:raise ValueError("Server ignored Range; refuse full archive")
                expected=f"bytes {start}-{end}/{SIZES[archive]}"
                if response.headers.get("Content-Range")!=expected:raise ValueError("Unexpected Content-Range")
                data=response.read(end-start+2)
            if len(data)!=end-start+1:raise ValueError("Unexpected Range length")
            path.write_bytes(data);self.bytes+=len(data)
            self.receipts.append({"archive":archive,"url":self.links[archive],"start":start,"end":end,"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()})
            dump(self.folder/"network-receipts.json",self.receipts)
        found=headers(data,start,archive,path)
        for item in found:self.index[archive][item["number"]]=item
        return found

    def find(self,archive,number):
        for attempt in range(24):
            if number in self.index[archive]:return self.index[archive][number]
            values=list(self.index[archive].values())
            lower=max((x for x in values if x["number"]<number),key=lambda x:x["number"],default={"number":0,"offset":0})
            upper=min((x for x in values if x["number"]>number),key=lambda x:x["number"],default={"number":max(1,len(self.labels[archive])+50),"offset":SIZES[archive]})
            if upper["offset"]<=lower["offset"]:
                # Source member order has small local reversals: scan both nearby positions.
                center=min(lower["offset"],upper["offset"])
            else:
                fraction=(number-lower["number"])/max(1,upper["number"]-lower["number"])
                center=lower["offset"]+fraction*(upper["offset"]-lower["offset"])
            width=WINDOW if attempt<10 else 8*1024*1024
            start=max(0,int(center-width/2)//512*512)
            found=self.fetch(archive,start,width)
            if not found:raise ValueError("No valid TAR image headers in probe")
            if attempt>12 and number not in self.index[archive]:
                self.fetch(archive,max(0,lower["offset"]-width//2),width*2)
            print(f"probe {archive} target={number:08d} observed={min(x['number'] for x in found)}..{max(x['number'] for x in found)} network={self.bytes}",flush=True)
        raise ValueError(f"Cannot safely locate official member {archive}/{number:08d}")

    def image_bytes(self,item):
        path=Path(item["cache"]);start=item["offset"]-item["cache_start"]
        with path.open("rb") as source:source.seek(start);data=source.read(item["size"])
        if len(data)!=item["size"]:
            self.fetch(item["archive"],item["offset"]-512,max(WINDOW,((item["size"]+1023)//512)*512))
            item=self.index[item["archive"]][item["number"]]
            with Path(item["cache"]).open("rb") as source:
                source.seek(item["offset"]-item["cache_start"]);data=source.read(item["size"])
        if len(data)!=item["size"]:raise ValueError("Incomplete image member")
        return data


def main():
    retriever=Retriever();candidates=[];retriever.labels={}
    for archive in SIZES:
        labels=json.loads((OLD/(archive+".labels.json")).read_text());retriever.labels[archive]=labels["images"]
        for i,name in enumerate(labels["images"]):
            if labels["recs"][i][:2] in PEOPLE and labels["labels"][i]==13 and labels["visibility"][i]==3:
                candidates.append({"archive":archive,"image_id":name,"annotation":{k:v[i] for k,v in labels.items() if k!="images"}})
    dump(ROOT/"source-normal-candidates.json",candidates)
    # Interleave recordings and uniformly spaced source IDs within each recording.
    grouped=defaultdict(list)
    for row in candidates:grouped[row["annotation"]["recs"]].append(row)
    ordered=[]
    for level in range(max(map(len,grouped.values()))):
        for group in sorted(grouped):
            rows=sorted(grouped[group],key=lambda x:x["image_id"])
            if level<len(rows):
                # Alternating endpoints gives broad views before neighboring frames.
                index=level//2 if level%2==0 else len(rows)-1-level//2
                ordered.append(rows[index])
    kept=[];seen=set();hashes=defaultdict(list);skipped=[]
    images=ROOT/"acquisition/images";images.mkdir(exist_ok=True)
    for row in ordered:
        if len(kept)>=150:break
        item=retriever.find(row["archive"],int(Path(row["image_id"]).stem))
        raw=retriever.image_bytes(item)
        with Image.open(io.BytesIO(raw)) as image:
            image=image.convert("RGB");pixel=hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest();perceptual=dhash(image)
        group=row["annotation"]["recs"]
        if pixel in seen or any((perceptual^h).bit_count()<=2 for h in hashes[group]):
            skipped.append({"archive":row["archive"],"image_id":row["image_id"],"reason":"exact_or_same_recording_dhash_le2"});continue
        seen.add(pixel);hashes[group].append(perceptual)
        destination=images/f"{row['archive'][:-4]}-{row['image_id']}";destination.write_bytes(raw)
        kept.append({**row,"path":destination.relative_to(ROOT).as_posix(),"original_file":item["original_file"],
                     "archive_offset":item["offset"],"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest(),
                     "pixel_sha256":pixel,"dhash":f"{perceptual:016x}","label":0,"expected_state_id":13,
                     "participant":group[:2],"recording":group,"split":"train","license":"Apache-2.0"})
        dump(ROOT/"acquisition.json",{"records":kept,"skipped":skipped,"network_bytes":retriever.bytes,"budget":BUDGET,"source":"official source normal labels; no inferred labels"})
        print("retained",len(kept),"participant",group[:2],"network",retriever.bytes,flush=True)
    counts=Counter(r["participant"] for r in kept)
    report={"records":kept,"skipped":skipped,"network_bytes":retriever.bytes,"budget":BUDGET,
            "participant_counts":dict(counts),"matching_eligible":all(counts[p]>0 for p in PEOPLE) and len(kept)>=30,
            "source":"official source normal labels; no inferred labels"}
    dump(ROOT/"acquisition.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['records','skipped']},indent=2),flush=True)


if __name__=="__main__":main()
