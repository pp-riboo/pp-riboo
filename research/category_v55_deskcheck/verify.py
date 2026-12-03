"""Verify committed inputs/labels, retained pixels, and the privacy amendment."""
from collections import Counter
from PIL import Image
from acquire import HERE, R, base
from freeze import union_area


def main():
    current=base.read(HERE/"frozen.json")
    assert current["model_lock"]==base.sha((R/"category_v55/frozen.json").read_bytes())
    assert current["previous_lock"]==base.sha((HERE/"initial-audit/frozen.json").read_bytes())
    for name,value in current["files"].items():
        assert base.sha((HERE/name).read_bytes())==value,name
    records=base.read(HERE/"inputs.json")
    labels={r["id"]:r for r in base.read(HERE/"labels.json")}
    exc=base.read(HERE/"privacy-review.json")["removed"]
    assert {r["id"] for r in records}==set(labels) and set(labels).isdisjoint(exc)
    assert len(records)==current["retained"]==len(list((HERE/"photos").glob("*.png")))==22
    assert all(not (HERE/"photos"/(key.split("-")[-1]+".png")).exists() for key in exc)
    for r in records:
        p=HERE/r["image"];a=labels[r["id"]]
        assert base.sha(p.read_bytes())==r["sha256"]
        with Image.open(p) as im: assert not im.info and not im.getexif() and im.mode=="RGB"
        assert a["label"]=="lego" and a["clutter"] is True
        assert a["single_target"]==(len(a["boxes"])==1)
        assert 0<a["area_fraction"]<=.1 and abs(union_area(a["boxes"])-a["box_union_fraction"])<1e-8
        assert a["bbox"] in a["boxes"]
    print("Verified",len(records),"whole photos,",sum(len(r["boxes"]) for r in labels.values()),"published boxes.",
          dict(Counter(r["single_target"] for r in labels.values())))


if __name__=="__main__":
    main()
