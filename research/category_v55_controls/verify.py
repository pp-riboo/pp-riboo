"""Offline integrity check of the screened training and development inputs."""
from collections import Counter
import hashlib
from PIL import Image
from prepare import HERE, RESEARCH, read


def main():
    audit = read(HERE/"audit.json")
    raw = (HERE/"manifest.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==audit["manifest_sha256"]
    rows = read(HERE/"manifest.json")["rows"]
    roles, pixels = {}, set()
    listed = set()
    for r in rows:
        path = (RESEARCH/r["path"]).resolve()
        assert path.parent==(HERE/"photos").resolve()
        listed.add(path.name)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r["sha256"]
        assert r["split"] in {"train","dev"} and roles.setdefault(r["group"],r["split"])==r["split"]
        with Image.open(path) as im:
            assert im.mode=="RGB" and not im.info and not im.getexif()
            h=hashlib.sha256(im.tobytes()).hexdigest()
        assert h==r["rgb_sha256"] and h not in pixels
        pixels.add(h)
    assert listed=={p.name for p in (HERE/"photos").glob("*.png")}
    assert not {r["id"] for r in rows}.intersection(audit["excluded_ids"])
    print("Verified",len(rows),"pixel-only public controls", dict(Counter(r["source"] for r in rows)))


if __name__=="__main__":
    main()
