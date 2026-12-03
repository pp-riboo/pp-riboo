"""Compare a single supplied brick/crop against a bounded gallery. No image retention."""
import argparse
import json
from runtime54 import HERE, PARENT, Image, ImageOps, np, prior, torch, read, digest, extract, shape, bank_features, Verifier


@torch.inference_mode()
def identify(path, expected, catalog, box):
    root=HERE.parents[1]
    if not path.resolve().is_relative_to(root):
        raise ValueError("Select an input image inside this project")
    if expected not in catalog or len(catalog)<2 or len(set(catalog))!=len(catalog):
        raise ValueError("Specify two or more distinct catalogue IDs, including the expected ID")
    locked=read(HERE/"frozen.json")
    assert all(digest(HERE/n)==checksum for n,checksum in locked["files"].items())
    ck=torch.load(HERE/"model.pt",map_location="cpu",weights_only=True)
    model=Verifier(ck["dim"]).cuda().eval()
    model.load_state_dict(ck["state"])
    encoder=prior.Extractor()
    metric,_=prior.load_metric()
    available=[dict(r,root="parts_v47") for r in read(prior.CORPUS/"manifest.json") if r["domain"]=="render"]
    available+= [r for r in read(HERE/"additional.json") if r["domain"]=="render"]
    available+= [dict(r,part_id=r["part"],root=PARENT.name) for r in read(PARENT/"cross-data.json")["refs"]]
    gallery=[];refs=[]
    for part in catalog:
        candidates=[r for r in available if r["part_id"]==part]
        if len(candidates)<2:
            raise ValueError(f"Insufficient catalogue views for {part}")
        start=len(refs);refs+=candidates;gallery.append(list(range(start,len(refs))))
    with Image.open(path) as original:
        image=ImageOps.exif_transpose(original).convert("RGB")
        if box:
            x,y,X,Y=box
            if not (0<=x<X<=image.width and 0<=y<Y<=image.height):
                raise ValueError("Crop must use the displayed image's upright pixel coordinates")
            image=image.crop(box)
        rgb=np.asarray(image)
    q=encoder.features(prior.canvas(rgb)[None]).cuda()
    qs=torch.from_numpy(shape(rgb)[None]).cuda()
    g,gs=extract(refs,encoder)
    scores=model(bank_features(metric,q,qs,g,gs,gallery))
    rank,ok=prior.policy(scores,locked["gate"])
    observed=catalog[int(rank[0])] if bool(ok[0]) else None
    return dict(expected=expected,observed=observed,decision="retake" if observed is None else
                ("expected_part" if observed==expected else "different_part"),
                scope="single visible part crop",can_advance=False)


if __name__=="__main__":
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path);p.add_argument("--expected",required=True)
    p.add_argument("--candidates",nargs="+",required=True);p.add_argument("--box",type=int,nargs=4)
    a=p.parse_args()
    print(json.dumps(identify(a.image,a.expected,a.candidates,a.box)))
