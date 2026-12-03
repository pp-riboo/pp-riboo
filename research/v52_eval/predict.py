"""Target detection only. Reads RGB, references, fixed model and baseline predictions."""
from pathlib import Path
import shutil
import sys
import numpy as np
import torch
import cv2
from PIL import Image
from protocol import HERE, MODEL, PRIOR, RESEARCH, read, write, digest


def outcome(scores, index):
    values = np.asarray(scores, dtype=float).reshape(-1)
    assert np.isfinite(values).all()
    if index is not None:
        index = int(index)
        assert index == int(values.argmax())
    return dict(scores=values.tolist(), index=index)


def select(scores, gate):
    return int(np.argmax(scores)) if len(scores) and max(scores) >= gate else None


def main():
    if (HERE/"ranking-frozen.json").exists():
        raise RuntimeError("Ranking already frozen")
    protocol = read(HERE/"protocol.json")
    assert digest(HERE/"protocol.py") == protocol["protocol_source"]
    assert digest(PRIOR/"predictions.json") == protocol["regression_predictions"]
    assert digest(HERE/"protocol.json")==read(HERE/"acquired.json")["protocol_sha256"]
    locks = {key:digest(RESEARCH/name/"frozen.json") for key,name in [
        ("v50","target_v50_calibrated"),("v51","real_v51"),("v52","v52_detector")]}
    verified = read(PRIOR/"predictions-frozen.json")
    for key in ("v50","v51"):
        assert locks[key]==verified["models"][key]
    sys.path[:0] = [str(MODEL),str(RESEARCH/"real_v51"),str(RESEARCH/"proposals_v49_native")]
    import runtime52, runtime51, runtime49
    runtime49.setup(5206)
    detector = runtime49.old.load_selected()[0]
    generator = runtime49.ProposalGenerator(use_sam=True)
    generator.generate.__globals__["HERE"] = HERE
    cache = HERE/"sam-cache"
    cache.mkdir(exist_ok=True)
    for item in (PRIOR/"sam-cache").glob("*.npz"):
        dest = cache/item.name
        if not dest.exists():
            shutil.copyfile(item,dest)
    recent = runtime52.Matcher52()
    base = runtime51.ProposalMatcher51()
    previous = read(PRIOR/"predictions.json")["rows"]
    assert len(previous)==120
    fresh = read(HERE/"acquired.json")["rows"]
    geometry = {r["model"]:{k:r[k] for k in ("center","diameter")} for r in previous}
    for key in geometry:
        refs = [RESEARCH/f"resources_v42/cache/{key}/templates/{i:03d}-0.png" for i in range(72)]
        recent.bank(key,refs)
        base.bank(key,refs)
    gates = {key: read(RESEARCH/name/"frozen.json")["policy"]["gate"] for key,name in [("v50","target_v50_calibrated"),("v51","real_v51")]}
    all_rows = previous + [dict(row,**geometry[row["model"]]) for row in fresh]
    rows = []
    with torch.inference_mode():
        for row in all_rows:
            key = row["model"]
            image = RESEARCH/row["image"]
            assert digest(image)==row["image_sha256"]
            with Image.open(image) as frame:
                rgb = np.array(frame.convert("RGB"))
            h,w = rgb.shape[:2]
            small = cv2.resize(rgb,(256,256))
            prob = detector.probabilities(torch.from_numpy(small.copy()).permute(2,0,1)[None])[0]
            initial = generator.generate(rgb,prob,detector.proposals(small,prob,.5))
            selected = recent.analyze(rgb,initial,prob,key)
            restricted = recent.analyze(rgb,initial,prob,key,expand=False)
            def boxes(proposals):
                return [(np.asarray(p["box"])*np.asarray([w,h,w,h])/256).tolist() for p in proposals]
            candidates, prefix = boxes(selected["proposals"]), boxes(initial)
            n = len(prefix)
            assert candidates[:n]==prefix and boxes(restricted["proposals"])==prefix
            methods = {"v52":outcome(selected["scores"],selected["index"]),
                       "v52_original_boxes":outcome(restricted["scores"],restricted["index"])}
            if row["scope"]=="fresh14":
                out = base.analyze_proposals(rgb,initial,prob,key)
                for name,scores in [("v50",out["v50_scores"]),("v51",out["scores"])]:
                    methods[name]=outcome(scores,select(scores,gates[name]))
            else:
                assert prefix==row["candidates"]
                for name in ("v50","v51"):
                    methods[name] = outcome(row[name+"_scores"],row[name+"_index"])
            for name,method in methods.items():
                limit = len(candidates) if name=="v52" else n
                assert len(method["scores"])==limit
            result = {k:row[k] for k in ("id","image","image_sha256","source","model","intrinsic","diameter","exif_orientation")}
            scope = {"fresh":"previous8", "previous112":"previous112", "fresh14":"fresh14"}[row["scope"]]
            rows.append(dict(result,scope=scope,original_count=n,candidates=candidates,methods=methods))
            if len(rows)%25==0:
                print("Ranked",len(rows),"of",len(all_rows),flush=True)
    write(HERE/"ranking.json",dict(rows=rows))
    assert locks["v52"]==digest(MODEL/"frozen.json")
    write(HERE/"ranking-frozen.json",dict(models=locks,protocol=digest(HERE/"protocol.json"),
        files={n:digest(HERE/n) for n in ("ranking.json","predict.py","pose.py","score.py","acquired.json")},
        old_boxes_reproduced=len(previous),answers_read=False))
    print("Frozen",len(rows),"predictions")


if __name__=="__main__":
    main()
