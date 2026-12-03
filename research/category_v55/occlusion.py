"""Post-score diagnostic on nine small single targets. Altered pixels never enter accuracy or training."""
import cv2
import numpy as np
from PIL import Image
import torch
from router import HERE,R,Encoders,digest,load_head,predict_probs,read,read_image,route,write_json


def remove_patch(im, rect):
    x,y,w,h = rect
    data = np.asarray(im)
    mask = np.zeros(data.shape[:2],dtype=np.uint8)
    mask[y:y+h,x:x+w] = 255
    return Image.fromarray(cv2.inpaint(data,mask,3,cv2.INPAINT_TELEA))


def rectangles(im, bbox):
    x,y,x1,y1 = bbox
    x0,y0 = max(0,int(x*im.width)-2),max(0,int(y*im.height)-2)
    right,bottom = min(im.width,int(np.ceil(x1*im.width))+2),min(im.height,int(np.ceil(y1*im.height))+2)
    w,h = right-x0,bottom-y0
    # Apply the same edit to the nearest disjoint patch of the same size, with
    # a gap. Fixed geometric ordering; no model score used to choose a control.
    controls = [(x0+w+3,y0),(x0-w-3,y0),(x0,y0+h+3),(x0,y0-h-3)]
    for a,b in controls:
        if 0<=a<=im.width-w and 0<=b<=im.height-h:
            return (x0,y0,w,h),(a,b,w,h)
    raise ValueError("No equal-size adjacent background patch fits")


@torch.inference_mode()
def main():
    ext = R/"category_v55_eval"
    predfile = HERE/"predictions.json"
    report = read(HERE/"evaluation.json")
    assert report["predictions_sha256"]==digest(predfile)
    saved = {r["id"]:r["arms"]["v55"] for r in read(predfile)["rows"]}
    records = read(ext/"inputs.json")
    entries = [r for r in read(ext/"labels.json") if r["id"] not in report["excluded_near_duplicates"]
               and r["label"]=="lego" and r.get("clutter") and r.get("single_target") and r["area_fraction"]<=.10]
    encoder = Encoders("cuda")
    head = load_head("cuda")
    result = []
    by_id = {r["id"]:r for r in entries}
    for start in range(0,len(records),6):
        batch = records[start:start+6]
        indices = [i for i,r in enumerate(batch) if r["id"] in by_id]
        if not indices:
            continue
        original = [read_image(ext/r["image"]) for r in batch]
        no_target, nearby = list(original), list(original)
        for i in indices:
            target,control = rectangles(original[i],by_id[batch[i]["id"]]["bbox"])
            no_target[i] = remove_patch(original[i],target)
            nearby[i] = remove_patch(original[i],control)
        runs = []
        for version in (original,no_target,nearby):
            signals,_,linear,tuned = encoder.batch(version)
            runs.append(predict_probs(head,signals,linear,tuned))
        for i in indices:
            row = by_id[batch[i]["id"]]
            p = torch.stack([run[i] for run in runs])
            assert torch.allclose(p[0].cpu(),torch.tensor(saved[row["id"]]["prob"]),atol=1e-4)
            result.append(dict(id=row["id"],source_family=row["source_family"],
                               prob_lego=p[:,1].tolist(),decision=route(p).tolist()))
    stats = dict(n=len(result),lego_confirmed=[sum(r["decision"][j]==1 for r in result) for j in range(3)],
        initially_confirmed_still_lego=[sum(r["decision"][0]==1 and r["decision"][j]==1 for r in result) for j in range(3)],
        mean_probability=[float(np.mean([r["prob_lego"][j] for r in result])) for j in range(3)])
    write_json(HERE/"occlusion-diagnosis.json",dict(prediction_lock=digest(predfile),
        order=["unaltered","inpaint_annotated_target","inpaint_nearby_equal_size_patch"],
        limits="Ablated photos are generated diagnostics. Residual edges, reflections and nearby context can survive. Not used for model or gate selection.",
        stats=stats,rows=result))
    print(stats)


if __name__=="__main__":
    main()
