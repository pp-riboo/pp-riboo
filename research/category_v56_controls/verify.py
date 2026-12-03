"""Verify fit/development partitions, source ownership, attribution and pixel-only files."""
from collections import Counter
from PIL import Image
from freeze import ROOT, HERE, read, sha, signature


def main():
    data=read(HERE/"manifest.json")
    audit=read(HERE/"audit.json")
    assert sha((HERE/"manifest.json").read_bytes())==audit["manifest_sha256"]
    seen=set()
    owners={}
    credits={r["id"]:r for r in read(HERE/"attribution.json")}
    for r in data["rows"]:
        path=(ROOT/r["path"]).resolve()
        assert path.parent==(HERE/"photos").resolve() and path not in seen
        assert sha(path.read_bytes())==r["sha256"] and f"{signature(path):016x}"==r["phash"]
        with Image.open(path) as im:
            assert im.format=="PNG" and im.mode=="RGB" and not im.info and not im.getexif()
        assert owners.setdefault(r["group"],r["split"])==r["split"]
        assert r["label"]==("origami" if r["kind"]=="origami" else "other")
        if r["source"] in {"abo","openimages"}:
            assert r["id"] in credits and "creativecommons.org/licenses/by/" in credits[r["id"]]["license"]
        seen.add(path)
    assert seen=={p.resolve() for p in (HERE/"photos").glob("*.png")}
    for s in ("train","dev"):
        assert dict(Counter(r["kind"] for r in data["rows"] if r["split"]==s))==data["counts"][s]
    print(len(seen),"clean real photos verified",data["counts"])


if __name__=="__main__":
    main()
