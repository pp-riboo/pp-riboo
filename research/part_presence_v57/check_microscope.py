"""Evaluate the frozen physical-slot verifier on a different published LEGO assembly."""
import hashlib
import json
from PIL import Image
import torch
from train import HERE, RESEARCH, SlotVerifier, crop, photo_difference, read, tensor


@torch.inference_mode()
def main():
    policy=read(HERE/"frozen.json")
    if hashlib.sha256((HERE/"model.pt").read_bytes()).hexdigest()!=policy["weights_sha256"]:
        raise ValueError("Unexpected verifier weights")
    ck=torch.load(HERE/"model.pt",map_location="cuda",weights_only=True)
    net=SlotVerifier().cuda().eval()
    net.load_state_dict(ck["state"])
    sources=RESEARCH/"manual_real_v57"
    results=[]
    for case in read(sources/"slot-cases.json")["cases"]:
        refs={}
        for frame in case["frames"]:
            path=sources/frame["path"]
            if hashlib.sha256(path.read_bytes()).hexdigest()!=frame["sha256"]:
                raise ValueError("Source photograph differs")
            with Image.open(path) as im:
                refs[frame["role"]]=tensor(crop(im,frame["bbox_xyxy"]))[None].cuda()
        for frame in case["frames"]:
            role=frame["role"]
            if role=="reference":
                continue
            a,b=refs["reference"],refs[role]
            score=net(a,b).sigmoid().item()
            base=photo_difference(a,b).item()
            results.append(dict(role=role,expected_design=case["design_id"],manual_page=case["manual_page"],
                                true_present=frame["present"],missing_score=score,
                                predicts_missing=score>=policy["cutoff"],
                                pixel_difference=base,baseline_missing=base>=policy["baseline_cutoff"]))
    out=dict(source="physical assembly photographs from a single published build sequence; manually supplied slot",
             truth="The before-installation photo is valid earlier progress, not a recorded assembly mistake.",
             model_sha256=policy["weights_sha256"],rows=results)
    (HERE/"microscope.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
    print(json.dumps(results))


if __name__=="__main__":
    main()
