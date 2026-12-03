"""Commit only manually screened real photo candidates, preserving v54 source groups."""
from collections import Counter
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from prepare import HERE, RESEARCH, read, save


# Indexes in the deterministic candidate arrays. All candidate pixels were reviewed.
# Paper diagrams, collages, illustrations, visible credits/URLs, people and ambiguous
# samples were excluded. For YCB-V, exclude complete camera traversals when any frame
# has legible board notes, a person/monitor, or an unclear visually brick-like object.
PAPER_EXCLUDED = {
    9,10,14,17,18,20,23,25,29,30,33,35,38,41,42,43,47,48,49,52,
    56,57,60,62,63,65,67,68,69,70,74,75,77,85,86,91,94,95,
    104,109,117,122,124,126,128,134,141,
}
YCB_EXCLUDED_SCENES = {
    "000004","000006","000008","000023","000036","000039","000040",
    "000043","000047","000066","000079",
}


def signature(im):
    small = np.asarray(ImageOps.grayscale(im).resize((32,32)), dtype=np.float32)
    coeffs = cv2.dct(small)[:8,:8].flatten()[1:]
    return int.from_bytes(np.packbits(coeffs > np.median(coeffs)).tobytes(),"big")


def main():
    prior = read(RESEARCH/"category_v54/manifest.json")["rows"]
    owners = {r["group"]: r["split"] for r in prior}
    fingerprints = {"train": [], "dev": []}
    for r in prior:
        with Image.open(RESEARCH/r["path"]) as im:
            raw = ImageOps.exif_transpose(im)
            raw = raw.crop(r["crop"]) if r["crop"] else raw
            fingerprints[r["split"]].append(signature(raw))

    accepted, denied, pixels = [], [], set()
    for prefix, rows in [("paper",read(HERE/"origami-candidates.json")),
                         ("other",read(HERE/"ycb-candidates.json"))]:
        for i,row in enumerate(rows):
            path=RESEARCH/row["path"]
            assert path.resolve().parent == (HERE/"photos").resolve()
            rejected = ((prefix=="paper" and i in PAPER_EXCLUDED) or
                        (prefix=="other" and row["group"].split("/")[-1] in YCB_EXCLUDED_SCENES))
            if rejected:
                denied.append(row["id"])
                continue
            split=row["split"]
            assert owners.setdefault(row["group"],split)==split
            with Image.open(path) as im:
                assert im.mode=="RGB" and not im.info and not im.getexif()
                pixel = hashlib.sha256(im.tobytes()).hexdigest()
                sig = signature(im)
            across=fingerprints["train" if split=="dev" else "dev"]
            if pixel in pixels or any((v^sig).bit_count()<=3 for v in across):
                denied.append(row["id"])
                continue
            pixels.add(pixel)
            fingerprints[split].append(sig)
            accepted.append(dict(row,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                 rgb_sha256=pixel))
    counts = {role:dict(Counter(r["label"] for r in accepted if r["split"]==role))
              for role in ("train","dev")}
    save(HERE/"manifest.json",dict(counts=counts,rows=accepted))
    selection=read(HERE/"ycb-selection.json")
    save(HERE/"audit.json",dict(reviewed_candidates={"origami":150,"other":len(selection)},
         candidate_ycb_scenes=len({r["scene"] for r in selection}),counts=counts,
         retained_ycb_scenes=len({r["group"] for r in accepted if r["source"]=="ycbv"}),
         prior_v54_groups_consistent=True,perceptual_hash_cross_role_max_rejected_distance=3,
         excluded_ids=denied,source_inputs="official real training scenes and prior fit/development designs",
         manifest_sha256=hashlib.sha256((HERE/"manifest.json").read_bytes()).hexdigest()))
    # Remove only transient derivatives from the two preparation passes in this folder.
    for ident in denied:
        path=HERE/"photos"/(ident+".png")
        assert path.parent.resolve()==(HERE/"photos").resolve()
        path.unlink(missing_ok=True)
    for kind, n in [("ycb",len(selection)),("origami",150)]:
        for group in range((n+19)//20):
            (HERE/f"{kind}-review-{group:02d}.jpg").unlink(missing_ok=True)
    print(counts,"accepted",len(accepted),"excluded",len(denied),flush=True)


if __name__=="__main__":
    main()
