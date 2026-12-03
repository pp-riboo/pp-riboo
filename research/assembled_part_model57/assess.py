"""Score fixed crop-level policies before and after real-assembly adaptation."""
from collections import Counter
from pathlib import Path
import argparse
import torch
from PIL import Image
from adapter import HERE,BASE,base,crop_box,AssembledRecognizer
from train import IDS,metrics
from acquire import R,read,write

def photos(folder,external):
    source=read(folder/"manifest.json")
    examples=[]
    for photo in source["photos"]:
        if not external and photo.get("role",photo.get("split"))!="test":continue
        path=(folder/photo["path"]).resolve()
        if not path.is_relative_to(folder.resolve()):raise ValueError("Unexpected photo path")
        with Image.open(path) as raw:
            im=raw.convert("RGB")
            for reg in photo["regions"]:
                normalized=reg.get("bbox_xyxy_norm",reg["bbox_xyxy"])
                examples.append(dict(part_id=str(reg["design_id"]),group=photo.get("group",folder.name),image=photo["path"],
                    instance=reg.get("instance_id",reg.get("instance")),bbox=normalized,
                    manual_page=reg.get("manual_page"),pixel=base.prep(crop_box(im,normalized))))
    return examples

def loose():
    result=[]
    for row in read(BASE/"manifest.json"):
        if row["role"] not in ("old45","additional","test"):continue
        with Image.open(R/row["root"]/row["path"]) as im:
            result.append(dict(part_id=row["part_id"],group=row["session"],image=row["path"],pixel=base.prep(im)))
    return result

@torch.inference_mode()
def score(examples):
    lock=read(HERE/"release.json")
    raw=torch.stack([r["pixel"] for r in examples]).cuda()
    report={}
    for label,net,gates in [("before",base.PartRecognizer().net,{"strict":lock["strict_gate"],"candidate":lock["baseline_candidate_gate"],"same_candidate_gate":lock["candidate_gate"]}),
                            ("after",AssembledRecognizer().net,{"strict":lock["strict_gate"],"candidate":lock["candidate_gate"]})]:
        logits=torch.cat([base.multiview(net,block) for block in raw.split(24)])
        for mode,gate in gates.items():
            decisions=base.decide(logits,IDS,gate)
            name=label+"_"+mode
            report[name]=metrics(examples,decisions)
            dec=[([IDS[i] for i in ix if i<len(IDS)],d) for ix,d in zip(logits.topk(3,-1).indices.tolist(),decisions)]
            report[name]["top3_correct"]=sum(r["part_id"] in ranking for r,(ranking,d) in zip(examples,dec))
            for row,(ranking,d) in zip(examples,dec):row[name]=dict(d,three_highest_ranked=ranking)
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=R/"assembled_part_photos57")
    p.add_argument("--external",action="store_true",help="All photos in a preassigned independent source")
    p.add_argument("--loose",action="store_true",help="Repeat the earlier loose photographs after freezing")
    p.add_argument("--name",required=True,choices=("new-assembly","source-holdout","previous-loose","previous-microscope"))
    options=p.parse_args()
    out=HERE/(options.name+".json")
    if out.exists():raise FileExistsError("Recorded evaluation already exists")
    examples=loose() if options.loose else photos(options.source,options.external)
    summary=score(examples) if examples else {}
    for r in examples:r.pop("pixel")
    write(out,dict(source=options.source.name if not options.loose else "parts_real_v57",examples=len(examples),
        photographed_parts=Counter(r["part_id"] for r in examples),group_count=len({r["group"] for r in examples}),
        fixed_policies=summary,per_image=examples))
    print(out.name,len(examples),summary)

if __name__=="__main__":main()
