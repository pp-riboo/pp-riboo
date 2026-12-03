"""Collect previously unused fit/development origami photographs and ABO candidates for visual review."""
import json
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from acquire import ROOT, HERE, dump, get, sha, pixels, sheets


def structural():
    prior55=json.loads((ROOT/"category_v55_controls/manifest.json").read_text("utf-8"))["rows"]
    design55={r["group"] for r in prior55 if r["source"]=="structural"}
    prior54=json.loads((ROOT/"category_v54/manifest.json").read_text("utf-8"))["rows"]
    designs54={r["group"] for r in prior54 if r["source"]=="structural"}
    previous_files={r["path"] for r in prior54}
    rows=json.loads((ROOT/"vision_finetune/results/origami/split.json").read_text("utf-8"))
    output=[]
    for split,role,cap in [("train","fit",48),("dev","development",20)]:
        seen=set()
        for item in sorted((r for r in rows if r["role"]==role),key=lambda r:sha(("56-"+r["path"]).encode())):
            group="structural/"+str(item["model_id"])
            path="domain_expansion/origami/extracted/"+item["path"]
            if group in seen|design55 or path in previous_files:
                continue
            # Some fit-side designs were seen by v54 on another raw frame. Use only
            # those from its corresponding split; preserve that lineage in the row.
            if any(r["group"]==group and r["split"]!=split for r in prior54 if r["source"]=="structural"):
                continue
            seen.add(group)
            raw=(ROOT/path).read_bytes()
            dest=HERE/"photos"/("fold-"+sha(raw)[:16]+".png")
            pixels(raw).save(dest)
            output.append(dict(id="f"+sha(raw)[:15],kind="origami",label="origami",source="structural",split=split,
                               group=group,path=dest.relative_to(ROOT).as_posix(),sha256=sha(dest.read_bytes()),
                               raw_sha256=sha(raw),prior_design_in_v54=group in designs54))
            if len(seen)>=cap:
                break
    return output


def main():
    candidates=json.loads((HERE/"candidates.json").read_text("utf-8"))
    products=json.loads((HERE/"abo-products.json").read_text("utf-8"))
    unique={}
    for product in products:
        for image_id,url in product["images"].items():
            unique.setdefault(image_id,(product["kind"],url))
    def fetch(entry):
        image_id,(kind,url)=entry
        raw=get(url)
        dest=HERE/"photos"/("abo-"+sha(image_id.encode())[:16]+".png")
        pixels(raw).save(dest)
        return dict(id="a"+sha(image_id.encode())[:15],kind=kind,label="other",source="abo",
                    group="abo56/"+kind,split="train",path=dest.relative_to(ROOT).as_posix(),
                    sha256=sha(dest.read_bytes()),raw_sha256=sha(raw),abo_image_id=image_id,
                    credit=dict(author="Amazon",source_page=url,license="https://creativecommons.org/licenses/by/4.0/"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        abo=list(pool.map(fetch,sorted(unique.items())))
    rows=candidates+abo+structural()
    dump(HERE/"all-candidates.json",rows)
    sheets(rows)
    print(Counter(r["source"] for r in rows))


if __name__=="__main__":
    main()
