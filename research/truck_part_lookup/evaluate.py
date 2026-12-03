"""Evaluate the already frozen v54 part-ID model on held-out public single-part photographs."""
from collections import Counter
import json
import hashlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "parts_transfer_v54"))
import runtime54 as rt


def check_photos(photos):
    prior_data = [rt.PARENT.parent / "parts_v47/manifest.json", rt.HERE / "additional.json",
                  *(rt.PARENT / f"additional-{s}.json" for s in ("train","dev","test"))]
    old = [r for path in prior_data for r in rt.read(path) if r.get("domain") == "photo"]
    names = {r["source_member"] for r in old}
    groups = {r["source_group"] for r in old}
    hashes = {r.get("pixel_sha256") for r in old}
    for r in photos:
        with rt.Image.open(HERE / r["path"]) as im:
            rgb = im.convert("RGB")
            if im.getexif():
                raise ValueError("Source metadata was retained")
            descriptor = rgb.width.to_bytes(4,"little")+rgb.height.to_bytes(4,"little")+rgb.tobytes()
        if (r["source_group"] in groups or r["source_member"] in names
                or hashlib.sha256(descriptor).hexdigest() in hashes):
            raise ValueError("A public assessment photograph overlaps with prior part data")


@rt.torch.inference_mode()
def main():
    policy = rt.read(rt.HERE / "frozen.json")
    if any(rt.digest(rt.HERE / n) != value for n, value in policy["files"].items()):
        raise ValueError("The frozen model or policy has changed")
    rows = rt.read(HERE / "manifest.json")
    refs = [r for r in rows if r["role"] == "reference"]
    photos = [r for r in rows if r["role"] == "evaluation"]
    # Re-encoded or repeated crops from one member are not independent test cases.
    unique = {}
    for r in photos:
        unique.setdefault(r["sha256"], r)
    photos = list(unique.values())
    check_photos(photos)
    ids = sorted({r["part_id"] for r in refs})
    gallery = [[i for i, r in enumerate(refs) if r["part_id"] == design] for design in ids]
    encoder = rt.prior.Extractor()
    metric, _ = rt.prior.load_metric()
    checkpoint = rt.torch.load(rt.HERE / "model.pt", map_location="cpu", weights_only=True)
    verifier = rt.Verifier(checkpoint["dim"]).cuda().eval()
    verifier.load_state_dict(checkpoint["state"])
    g, gs = rt.extract(refs, encoder)
    q, qs = rt.extract(photos, encoder)
    scores = verifier(rt.bank_features(metric, q, qs, g, gs, gallery))
    ranks, accepted = rt.prior.policy(scores, policy["gate"])
    results = []
    counts = {}
    for i, r in enumerate(photos):
        top = ids[int(ranks[i])]
        observed = top if bool(accepted[i]) else None
        outcome = "abstain" if observed is None else "correct" if observed == r["part_id"] else "wrong"
        counts.setdefault(r["part_id"], Counter())[outcome] += 1
        results.append(dict(truth=r["part_id"], group=r["source_group"], image=r["path"], top=top,
                            accepted=observed, outcome=outcome))
    output = dict(catalog=ids, references=len(refs), photographs=len(results), gate=policy["gate"],
                  unique_session_windows=len({r["source_group"] for r in photos}),
                  per_design=counts, by_image=results, training=False, deployed=False)
    (HERE / "results.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in output.items() if k!="by_image"}))


if __name__ == "__main__":
    main()
