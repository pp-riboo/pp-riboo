"""Check the published v52 results against their frozen inputs without a GPU or network."""
import json
import os
from pathlib import Path
from PIL import Image
from protocol import HERE, PRIOR, RESEARCH, MODEL, read, write, digest


def main():
    project=RESEARCH.parent
    preserved=read(RESEARCH/"target_v50_review/preserved-before.json")["files"]
    for pathname,expected in preserved.items():
        assert digest(project/pathname)==expected
    for root in (RESEARCH/"real_v51",PRIOR):
        lock="frozen.json" if root.name=="real_v51" else "predictions-frozen.json"
        for name,value in read(root/lock)["files"].items():
            assert digest(root/name)==value
    plan=read(HERE/"protocol.json")
    assert digest(HERE/"protocol.py")==plan["protocol_source"]
    assert digest(PRIOR/"predictions.json")==plan["regression_predictions"]
    reg={r["id"]:r for r in read(PRIOR/"predictions.json")["rows"]}
    ranks=read(HERE/"ranking-frozen.json")
    for name,value in ranks["files"].items():
        assert digest(HERE/name)==value
    assert ranks["models"]["v52"]==digest(MODEL/"frozen.json")
    assert ranks["protocol"]==digest(HERE/"protocol.json")
    pose=read(HERE/"predictions-frozen.json")
    assert pose["predictions"]==digest(HERE/"predictions.json") and pose["ranking"]==digest(HERE/"ranking-frozen.json")
    result=read(HERE/"evaluation-frozen.json")
    assert result["predictions"]==digest(HERE/"predictions-frozen.json") and result["comparison"]==digest(HERE/"comparison.json")
    report=read(HERE/"comparison.json")
    inp=read(HERE/"predictions.json")["rows"]
    assert len(inp)==len(report["rows"])==len(reg)+len(plan["fresh"])
    assert len({r["image_sha256"] for r in inp})==len(inp)
    fresh_count=0
    for row in inp:
        i=row["id"]
        assert digest(RESEARCH/row["image"])==row["image_sha256"]
        if i in reg:
            assert row["candidates"][:row["original_count"]]==reg[i]["candidates"]
            for method in ("v50","v51"):
                assert row["methods"][method]["index"]==reg[i][method+"_index"]
                assert row["methods"][method]["scores"]==reg[i][method+"_scores"]
                assert row["methods"][method]["pose"]==reg[i][method+"_pose"]
        else:
            assert i in {f["id"] for f in plan["fresh"]}
            with Image.open(RESEARCH/row["image"]) as image:
                assert not image.getexif()
            fresh_count+=1
    for values in report["summary"].values():
        for name in ("v50","v51","v52","v52_original_boxes"):
            m=values[name]
            assert m["correct"]+m["wrong"]+m["held"]==m["photos"]
            assert m["missing"]+m["rank_wrong_despite_available"]+m["raw_top_correct"]==m["photos"]
        v52=values["v52"]
        assert v52["available"]>=values["v51"]["available"]
        assert v52["available"]-values["v51"]["available"]==values["candidate_rescue"]["newly_available"]
    both=RESEARCH/"v52b_eval"
    b_lock=read(both/"evaluation-frozen.json")
    assert b_lock["comparison"]==digest(both/"comparison.json")
    assert b_lock["predictions"]==digest(both/"predictions-frozen.json")
    a_and_b=read(both/"comparison-arms.json")
    for arm,folder in [("v52A",MODEL),("v52B",MODEL/"uncapped")]:
        assert a_and_b["models"][arm]==digest(folder/"frozen.json")
    b=read(both/"comparison.json")
    assert b["annotations"]==report["annotations"]
    for x,y in zip(inp,read(both/"predictions.json")["rows"],strict=True):
        assert x["id"]==y["id"] and x["candidates"]==y["candidates"] and x["original_count"]==y["original_count"]
    for scope,both_metrics in a_and_b["summaries"].items():
        assert both_metrics["v52A"]==report["summary"][scope]["v52"]
        assert both_metrics["v52B"]==b["summary"][scope]["v52"]
    values=[os.environ.get(k,"").casefold() for k in ("USERNAME","USERPROFILE","COMPUTERNAME")]
    terms={t for v in values if len(v)>=2 for t in (v,v.replace(chr(92),"/"))}
    terms.update(json.dumps(t,ensure_ascii=True)[1:-1] for t in list(terms))
    scanned=[]
    for directory in [*RESEARCH.glob("v52_*"),both]:
        scanned.extend(p for p in directory.rglob("*") if p.suffix.lower() in {".py",".json",".jsonl",".md",".txt",".log",".mpd",".ldr"} and p.is_file())
    scanned.extend(p for p in [project/"README.md",project/"docs/v52-scene-and-parts.md"] if p.is_file())
    hits=[p.relative_to(project).as_posix() for p in scanned if any(t in p.read_text(encoding="utf-8",errors="replace").casefold() for t in terms)]
    assert not hits,hits
    out=dict(photos=len(inp),regression=len(reg),fresh=fresh_count,prior_files_preserved=len(preserved),
        original_candidates_retained=True,both_arms_identical_candidate_geometry=True,
        frozen_decisions_verified=True,private_identifier_hits=0,
        scanned_text_files=len(scanned),app_applied=False)
    write(HERE/"verification.json",out)
    print(out)


if __name__=="__main__":
    main()
