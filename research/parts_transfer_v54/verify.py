"""Recount frozen score files and check source splits and sanitized image files offline."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from PIL import Image

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"parts_v47"
PARENT=HERE.parent/"v52_parts"

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def totals(records, names, model, gate):
    data=Counter(dict.fromkeys(("photos","known","other","top1","correct","wrong","held",
                                 "unknown_false_accept","known_id_removed_false_accept"),0))
    def assess(values):
        first,second=sorted(range(len(values)),key=values.__getitem__,reverse=True)[:2]
        return first,values[first]>=gate["score"] and values[first]-values[second]>=gate["margin"]
    for row in records:
        values=row[model]
        i,accept=assess(values)
        data["photos"]+=1
        if row["catalog_truth"] not in names:
            data["other"]+=1;data["unknown_false_accept"]+=int(accept);continue
        data["known"]+=1
        truth=names.index(row["catalog_truth"])
        data["top1"]+=int(truth==i)
        data["correct" if truth==i else "wrong"]+=int(accept)
        data["held"]+=int(not accept)
        data["known_id_removed_false_accept"]+=int(assess([v for j,v in enumerate(values) if j!=truth])[1])
    return data


def main():
    plan=read(HERE/"plan.json")
    lock=read(HERE/"frozen.json")
    assert all(digest(HERE/n)==v for n,v in lock["files"].items())
    evaluation=read(HERE/"evaluation.json")
    assert not evaluation["app_applied"] and digest(HERE/"frozen.json")==evaluation["freeze_sha256"]
    for name in ("fresh_families","legacy","external_known_boxes"):
        rows=read(HERE/f"{name}-scores.json")
        for k,g in (("v52","v52_gate"),("v54","gate")):
            assert totals(rows["queries"],rows["catalog"],k,lock[g])==evaluation["groups"][name][k]
    extra=read(HERE/"additional.json")
    assert digest(HERE/"additional.json")==plan["additional_data_sha256"]
    prior=read(OLD/"manifest.json")
    for role in ("train","dev","test"):
        prior+=read(PARENT/f"additional-{role}.json")
    assert not {r["canonical_family"] for r in prior}&{r["canonical_family"] for r in extra}
    prior_blocks={r["source_group"] for r in prior}
    groups={k:[r for r in extra if r["split"]==k] for k in ("train","fresh")}
    assert not {r["source_group"] for r in groups["train"]}&{r["source_group"] for r in groups["fresh"]}
    assert not prior_blocks&{r["source_group"] for r in extra}
    assert not {r["canonical_family"] for r in groups["fresh"]}&set().union(*map(set,plan["families"].values()))
    assert len({r["pixel_sha256"] for r in extra})==len(extra)
    assert not {r["pixel_sha256"] for r in extra}&{r["pixel_sha256"] for r in prior}
    for r in extra:
        p=HERE/r["path"]
        assert digest(p)==r["sha256"]
        with Image.open(p) as im:
            assert im.mode=="RGB" and not im.getexif() and not im.info
    print("Frozen weights, three score comparisons, disjoint families/blocks/pixels and",len(extra),"public images verified")

if __name__=="__main__":
    main()
