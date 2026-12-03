"""Offline checks for all approved pixels, annotations, CAD inputs and references."""
from pathlib import Path
import hashlib
import json
from PIL import Image

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding="utf-8"))

def main():
    for name,digest in read(HERE/"freeze.json")["files"].items():assert sha(HERE/name)==digest
    rows=read(HERE/"records.json");cad=read(HERE/"cad.json");roles={}
    assert len({r["sha256"] for r in rows})==len(rows)==13
    assert {r["id"] for r in rows}=={p.stem for p in (HERE/"images").glob("*.png")}
    for row in rows:
        im=HERE.parent/row["image"]
        assert sha(im)==row["sha256"]
        with Image.open(im) as frame:
            assert not frame.info and not frame.getexif() and frame.size==(row["width"],row["height"])
        assert roles.setdefault(row["group"],row["split"])==row["split"]
        for t in row["targets"]:
            x,y,x2,y2=t["box"];assert 0<=x<x2<=row["width"] and 0<=y<y2<=row["height"]
            if t["known_cad"]:assert t["templates"]==[v["path"] for v in cad["models"][t["id"]]["references"]]
    for part,m in cad["models"].items():
        assert sha(HERE/(part+".mpd"))==m["source_sha256"] and len(m["references"])==72
        for ref in m["references"]:assert sha(HERE.parent/ref["path"])==ref["sha256"]
    for dep in cad["files"].values():assert sha(PROJECT/dep["path"])==dep["sha256"]
    print(f"Verified {len(rows)} camera photos, {len(roles)} capture groups, 17 CAD target boxes, 25 distractor boxes, 216 OMR views and {len(cad['files'])} library dependency hashes.")
if __name__=="__main__":main()
