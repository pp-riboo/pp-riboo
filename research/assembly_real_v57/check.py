"""Verify held-image identity, source separation, and the same path used for single-photo inference."""
import hashlib
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from model import HERE,ROOT,Features,Segment,read,write,score,sha

def compact(path):
    with Image.open(path) as im:
        corrected=ImageOps.exif_transpose(im).convert("RGB")
        w,h=corrected.size
        middle=corrected.crop((w*.175,h*.175,w*.825,h*.825))
        reduced=np.asarray(middle.resize((32,32),Image.Resampling.LANCZOS)).astype(np.float32)
    gray=cv2.cvtColor(reduced,cv2.COLOR_RGB2GRAY)
    coeff=cv2.dct(gray)[:8,:8].flatten()[1:]
    return coeff>np.median(coeff),reduced

def main():
    rows=read(HERE/"manifest.json")
    roles={}
    for r in rows:
        for path in [r["image"],*r["references"]]:
            assert roles.setdefault(path,r["split"])==r["split"]
    photos=sorted(roles)
    derived=[compact(ROOT/p) for p in photos]
    h=np.stack([d[0] for d in derived]);rgb=np.stack([d[1] for d in derived])
    near=[]
    for i,p in enumerate(photos):
        candidates=np.flatnonzero(((h[i]^h[i+1:]).sum(-1)<=6))+i+1
        for j in candidates:
            if roles[p]!=roles[photos[j]] and np.abs(rgb[i]-rgb[j]).mean()<=4:
                near.append([p,photos[j]])
    testrows={r["image"]:r for r in rows if r["split"]=="test"}
    target=next(r for r in read(HERE/"held-predictions.json") if r["label"] and r["v57_warning"] and r["peak_hits"])
    request=testrows[target["image"]]
    features=Features()
    input_path=ROOT/target["image"]
    refs=[ROOT/p for p in request["references"]]
    result=score(input_path,refs,features=features)
    assert result["missing_candidate"] and result["specific_design_id"] is None and not result["can_advance"]
    # cuDNN has a different FP32 convolution path for a single capture and for
    # the minibatch used in evaluation. Reproduce each independently.
    x,_=features.input(input_path,refs)
    ck=torch.load(HERE/"model.pt",map_location="cpu",weights_only=True)
    net=Segment().cuda().eval()
    net.load_state_dict(ck["state"])
    with torch.inference_mode():
        one=float(net(x[None].cuda())[0][0])
        batch=float(net(x[None].cuda().repeat(24,1,1,1))[0][0])
    assert abs(result["score"]-one)<1.e-5 and abs(batch-target["v57_score"])<1.e-4
    assert (batch>=ck["threshold"])==result["missing_candidate"]
    assert np.max(np.abs(np.asarray(result["peak"])-target["point"]))<1.e-6
    ext=read(HERE/"external-manifest.json")
    assert len({i["blob"] for i in ext})==len(ext)==16
    for r in ext:
        assert sha(HERE/r["path"])==r["sha256"]
        with Image.open(HERE/r["path"]) as im:
            assert not im.getexif() and im.mode=="RGB"
    write(HERE/"audit.json",dict(mad_query_and_reference_files=len(photos),cross_split_repeated_bytes=0,
        cross_split_near_candidates=near,rule="center 65 percent: 63 AC pHash bits Hamming <=6 AND RGB mean absolute difference <=4/255 on a 32x32 crop. Does not prove different capture sessions.",
        new_external_checked_unique_source_blobs=len(ext),external_exif_present=0,example=request["image"],single_photo_inference=result,
        single_vs_batch_absolute_score_difference=abs(one-batch), batch_replays_archived_score=True,
        run_research_only=True))
    print("Cross-split close matches:",len(near)," | single input path: OK")

if __name__=="__main__":
    main()
