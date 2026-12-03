"""Development-only paired check of full-scene versus supplied LEGO-region input."""
from collections import Counter, defaultdict
import json
from statistics import median

import torch
from model import HERE,R,LABELS,load_arm,read,read_image,resize,tensor,route


@torch.no_grad()
def main():
    output=HERE/"development-diagnosis.json"
    if output.exists():
        raise FileExistsError("Preserve the completed diagnostic")
    rows=[r for r in read(HERE/"manifest.json")["rows"] if r["split"]=="dev"]
    data=[]
    full=[]
    region_ids=[]
    area=[]
    for i,row in enumerate(rows):
        im=read_image(R/row["path"])
        if row["crop"]:
            x,y,X,Y=row["crop"]
            region_ids.append(i)
            full.append(tensor(resize(im)))
            area.append((X-x)*(Y-y)/(im.width*im.height))
            im=im.crop(row["crop"])
        data.append(tensor(resize(im)))
    assert all(rows[i]["source"]=="mobilebrick" for i in region_ids)
    report={"median_region_fraction_of_whole_scene":median(area),"paired_frames":len(full),"arms":{}}
    for name in ("linear","tuned"):
        model=load_arm(name,"cuda")
        def scores(tensors):
            return torch.cat([model(torch.stack(tensors[i:i+48]).cuda()).softmax(1).cpu()
                              for i in range(0,len(tensors),48)])
        p=scores(data)
        counts=defaultdict(Counter)
        for row,top,decision in zip(rows,p.argmax(1).tolist(),route(p).tolist()):
            c=counts[row["source"]]
            c["n"]+=1
            c["top_correct"]+=int(top==LABELS.index(row["label"]))
            c["accepted_correct"]+=int(decision==LABELS.index(row["label"]))
            c["held"]+=int(decision==3)
        q=scores(full)
        cropped=p[region_ids]
        lego=LABELS.index("lego")
        paired={}
        for label,v in (("crop",cropped),("whole",q)):
            accepted=route(v)
            paired[label]=dict(lego_top=int((v.argmax(1)==lego).sum()),lego_accepted=int((accepted==lego).sum()),
                               held=int((accepted==3).sum()))
        report["arms"][name]=dict(by_source=counts,mobilebrick=paired)
    output.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("paired frames",len(full), {k:v["mobilebrick"] for k,v in report["arms"].items()})

if __name__=="__main__":
    main()
