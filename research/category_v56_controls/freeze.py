"""Curate controls, exclude prior source/visual overlaps and commit scene-level splits."""
from collections import Counter, defaultdict
import json
import re
from PIL import Image, ImageOps
import cv2
import numpy as np
from acquire import ROOT, HERE, dump, sha

# Human review of contact sheets. Exclude ambiguous projections, artwork, hands,
# labels with personal-looking text, credits inside pixels and multimedia collages.
OI = [0,4,13,16,18,20,22,23,24,27,29,31,32,33,34,36,
      39,41,42,43,44,45,47,48,50,51,52,54,
      57,62,63,65,67,68,69,70,72,73,74,75,78,81,82,83,84,
      86,87,88,89,90,91,92,94,96,97,100,102,103,104,106,108]
ABO = [157]
FOLDS = [200,202,204,206,207,208,209,210,211,212,213,214,215,216,217,219,220,
         221,223,224,225,227,228,229,230,231,233,235,236,238,240,242,243,245,246,
         249,252,253,254,256,257,258,260,262,263,264]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def signature(path):
    with Image.open(path) as raw:
        im=ImageOps.exif_transpose(raw).convert("RGB")
        im=np.asarray(im.resize((48,48)))
    g=cv2.resize(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),(32,32)).astype(np.float32)
    dct=cv2.dct(g)[:8,:8].flatten()[1:]
    return int.from_bytes(np.packbits(dct>np.median(dct)).tobytes(),"big")


def old_inputs():
    prior=[]
    texts=[]
    for name in ("category_v54_external","category_v55_eval","category_v55_deskcheck","category_v55_scenecheck"):
        folder=ROOT/name
        prior += [signature(folder/row["image"]) for row in read(folder/"inputs.json")]
        if (folder/"attribution.json").exists():
            texts += [(" ".join(str(v.get(key,"")) for key in ("creator","credit","source","title"))).casefold()
                      for v in read(folder/"attribution.json")]
    return prior,texts


def document_overlap(rows):
    prior,lic=old_inputs()
    out=[]
    for row in rows:
        ph=signature(ROOT/row["path"])
        reason=""
        if min((ph^p).bit_count() for p in prior)<=5:
            reason="near visually identical to old reserved photo"
        if row["source"]=="openimages":
            cr=row["credit"]
            tokens=[cr["author"].casefold(),cr["author_profile"].strip("/").split("/")[-1].casefold(),cr["source_page"].strip("/").split("/")[-1]]
            if any(len(t)>=4 and t in s for t in tokens for s in lic):
                reason="same Flickr credit or original ID in older reserved source metadata"
        if reason:
            out.append(dict(id=row["id"],reason=reason))
    return out


def main():
    candidates=read(HERE/"all-candidates.json")
    selected=[candidates[i] for i in OI+ABO+FOLDS]
    exclusions=document_overlap(selected)
    selected=[r.copy() for r in selected if not any(a["id"]==r["id"] for a in exclusions)]
    owner={}
    for kind in ("sharpener","origami","stapler"):
        groups={r["group"] for r in selected if r["kind"]==kind and r["source"]=="openimages"}-owner.keys()
        ordered=sorted(groups,key=lambda g:sha(("56/split/"+g).encode()))
        dev=max(1,round(.23*len(ordered)))
        owner.update({g:("dev" if i<dev else "train") for i,g in enumerate(ordered)})
    for row in selected:
        if row["source"]=="openimages":
            row["split"]=owner[row["group"]]
    signatures={s:[] for s in ("train","dev")}
    signatures_old={s:[] for s in ("train","dev")}
    # v55 stores whole-frame perceptual hashes in the same convention.
    for row in read(ROOT/"category_v55/manifest.json")["rows"]:
        signatures_old[row["split"]].append(int(row["phash"],16))
    for split in ("train","dev"):
        signatures_old[split]=set(signatures_old[split])
    rows=[]
    credits=[]
    for r in sorted(selected,key=lambda r:(r["split"]!="train",r["id"])):
        ph=signature(ROOT/r["path"])
        opposite="dev" if r["split"]=="train" else "train"
        if any((ph^p).bit_count()<=4 for p in signatures_old[opposite]) or any((ph^p).bit_count()<=5 for p in signatures[opposite]):
            exclusions.append(dict(id=r["id"],reason="across-split perceptual duplicate"))
            continue
        if any((ph^p).bit_count()<=3 for p in signatures[r["split"]]):
            exclusions.append(dict(id=r["id"],reason="similar view within split"))
            continue
        signatures[r["split"]].append(ph)
        cr=r.pop("credit",None)
        if cr:
            credits.append(dict(id=r["id"],**cr))
        r["phash"]=f"{ph:016x}"
        rows.append(r)
    counts={s:dict(Counter(r["kind"] for r in rows if r["split"]==s)) for s in ("train","dev")}
    assert all(set(c)=={"stapler","sharpener","origami"} for c in counts.values())
    assert len({(r["group"],r["split"]) for r in rows})==len({r["group"] for r in rows})
    dump(HERE/"attribution.json",credits)
    dump(HERE/"manifest.json",dict(counts=counts,rows=rows))
    dump(HERE/"audit.json",dict(candidate_count=len(candidates),visually_reviewed=len(candidates),
        eligible_indices=OI+ABO+FOLDS,excluded_source_or_duplicate=exclusions,
        manifest_sha256=sha((HERE/"manifest.json").read_bytes()),counts=counts))
    keep={r["path"] for r in rows}
    # Every removed path is a temporary, generated candidate under this package.
    for r in candidates:
        p=(ROOT/r["path"]).resolve()
        assert p.parent==(HERE/"photos").resolve()
        if r["path"] not in keep:
            p.unlink(missing_ok=True)
    for p in HERE.glob("review-*.jpg"):
        p.unlink()
    for name in ("candidates.json","all-candidates.json"):
        (HERE/name).unlink(missing_ok=True)
    print(counts,Counter(r["source"] for r in rows),len(exclusions))


if __name__=="__main__":
    main()
