"""Visual near-duplicate screening against earlier public routing data without predictions."""
from collections import Counter
import numpy as np
from PIL import Image,ImageOps
from verify import HERE,R,read
import json

def thumb(path,box=None):
    with Image.open(path) as im:
        im=ImageOps.exif_transpose(im).convert("RGB")
        if box:im=im.crop(box)
        small=im.resize((20,20),Image.Resampling.BILINEAR)
        gray=np.asarray(im.resize((9,8),Image.Resampling.BILINEAR).convert("L"))
    return np.asarray(small,dtype=np.int16),int.from_bytes(np.packbits(gray[:,1:]>gray[:,:-1]).tobytes(),"big")

def main():
    rows=read(HERE/"manifest.json")["rows"]
    current={r["id"]+"/"+side:thumb(R/r[side]) for r in rows for side in ("positive","negative")}
    views={}
    for version in ("category_v54","category_v55"):
        for r in read(R/version/"manifest.json")["rows"]:
            path=(R/r["path"]).resolve();views[path,None]=version
            if r.get("crop"):views[path,tuple(r["crop"])]=version
    for name in ("category_v54_external","category_v55_eval","category_v55_scenecheck","category_v55_deskcheck"):
        for r in read(R/name/"inputs.json"):
            views[(R/name/r["image"]).resolve(),None]=name
    stem={};counts=Counter()
    for (path,box),src in views.items():
        old,signature=thumb(path,box);counts[src]+=1
        for event,(now,new) in current.items():
            if (signature^new).bit_count()<=6 and np.abs(old-now).mean()<=8:
                stem[event]={"prior_release":src,"thumbnail_mean_absolute_error":float(np.abs(old-now).mean())}
    (HERE/"prior-overlap.json").write_text(json.dumps(dict(new_frames=len(current),prior_distinct_views=len(views),
        last_owner_counts=counts,screen="20x20 RGB mean absolute difference <=8 and 64-bit dHash distance <=6",
        possible_duplicates=stem),indent=2),encoding="utf8")
    print("Compared",len(current),"frames against",len(views),"prior views. Possible duplicates",len(stem))

if __name__=="__main__":main()
