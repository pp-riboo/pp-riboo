"""Research CLI. Inspect one already isolated brick or an explicitly supplied region."""
import argparse
from runtime import *


def make_bank(extractor, part_ids):
    source = read(CORPUS/"manifest.json")
    additional = read(ROOT/"cross-data.json")["refs"] if (ROOT/"cross-data.json").is_file() else []
    if len(set(part_ids)) != len(part_ids) or len(part_ids) < 2:
        raise ValueError("Choose at least two distinct catalog IDs")
    groups=[]
    for pid in part_ids:
        refs=[dict(r,root=CORPUS.name) for r in source if r["part_id"]==pid and r["domain"]=="render"]
        if not refs:
            refs=[dict(r,root=ROOT.name) for r in additional if r["part"]==pid]
        if not refs:
            raise ValueError(f"Unavailable catalog ID {pid}")
        groups.append(features_for(refs,extractor).cuda())
    return groups


@torch.inference_mode()
def identify(model,gate,extractor,rgb,parts,gallery,expected):
    if expected not in parts:
        raise ValueError("Expected ID must be present in the comparison catalog")
    query=extractor.features(canvas(rgb)[None]).cuda()
    scores=lookup(model,query,gallery)
    best,accept=policy(scores,gate)
    observed=parts[int(best[0])] if bool(accept[0]) else None
    return dict(decision="retake" if observed is None else ("expected_part" if observed==expected else "different_part"),
                expected_id=expected,observed_id=observed,
                candidate_scores={p:round(float(s),6) for p,s in zip(parts,scores[0])},
                threshold=gate,scope="one isolated visible part; research output")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path)
    p.add_argument("--expected",required=True)
    p.add_argument("--candidates",nargs="+",required=True)
    p.add_argument("--box",nargs=4,type=int,metavar=("X","Y","RIGHT","BOTTOM"))
    args=p.parse_args()
    with Image.open(args.image) as image:
        rgb=np.asarray(image.convert("RGB"))
    if args.box:
        x,y,X,Y=args.box
        if not (0<=x<X<=rgb.shape[1] and 0<=y<Y<=rgb.shape[0]):
            raise ValueError("The box must be inside the given image")
        rgb=rgb[y:Y,x:X]
    model,gate=load_metric()
    ext=Extractor()
    print(json.dumps(identify(model,gate,ext,rgb,args.candidates,make_bank(ext,args.candidates),args.expected)))


if __name__=="__main__":
    main()
