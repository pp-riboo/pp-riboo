"""Compare saved models on fixed photographs, keeping ROI and whole-frame outcomes apart."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from scene import HERE, ProposalGenerator, box_iou, cut, get_model, identify, open_local, proposals, supplement


def pairs(labels, predictions, joint):
    neighbors = []
    for truth in labels:
        matches = []
        for j, prediction in enumerate(predictions):
            iou = box_iou(truth["bbox_xyxy_norm"], prediction["box"])
            if iou >= .5 and (not joint or truth["design_id"] == prediction["design"]):
                matches.append((iou,j))
        neighbors.append([j for _,j in sorted(matches,reverse=True)])
    owner = {}

    def place(i, tried):
        for j in neighbors[i]:
            if j in tried:
                continue
            tried.add(j)
            if j not in owner or place(owner[j], tried):
                owner[j] = i
                return True
        return False

    for i in range(len(labels)):
        place(i,set())
    return {i:j for j,i in owner.items()}


def strict_predictions(rows, gate):
    result = []
    for row in rows:
        row = dict(row)
        if row["score"] < gate["prob"] or row["margin"] < gate["margin"]:
            row.update(design=None, steps=[])
        result.append(row)
    return result


def measure(truth, auto, crops, product):
    tally = Counter(reviewed=len(truth), proposals=len(auto), accepted=sum(bool(r["design"]) for r in auto))
    tally["located"] = len(pairs(truth, auto, joint=False))
    correct = pairs(truth, auto, joint=True)
    tally["id_and_location"] = len(correct)
    annotated_pages = 0
    for i, r in enumerate(truth):
        part = r["design_id"]
        offered = auto[correct[i]]["steps"] if i in correct else []
        if product == "31146":
            # Separate chosen product with only a partial manual index; only 3001 is
            # a preverified test target here. Never derive truth from model output.
            expected = ("truck", 56, 39) if part == "3001" else None
        else:
            expected = (r["component"], r["step"], r["page"])
        if expected:
            tally["with_manual_truth"] += 1
            steps = {(s["component"],s["step"],s["page"]) for s in offered}
            if expected in steps:
                annotated_pages += 1
                tally["unique_step"] += len(steps) == 1
                tally["unique_if_user_selects_module"] += sum(s[0] == expected[0] for s in steps) == 1
        prediction = crops[i]
        tally["given_box_top1"] += prediction["top"] == part
        tally["given_box_correct"] += prediction["design"] == part
        tally["given_box_wrong"] += prediction["design"] not in (None,part)
        if part == "3001":
            tally["brick_count"] += 1
            tally["brick_top_plate"] += prediction["top"] in {"2445","3023","3832","4282","3034","3795","3020","4477","60479","3710","3031","3021","3022","3069b"}
    tally["correct_manual_candidates"] = annotated_pages
    tally["page_offers_total"] = sum(bool(r["steps"]) for r in auto)
    return dict(tally), correct


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["new-photographer","actual-manual","previous-manual","previous-bricks","development"])
    opt = p.parse_args()
    file, product = {
        "new-photographer": (HERE.parent/"assembled_photos58/test.json", "31146"),
        "development": (HERE.parent/"assembled_photos58/train-dev.json", "31146"),
        "actual-manual": (HERE/"manual-truth.json", "microscope"),
        "previous-manual": (HERE.parent/"manual_real_v57/manifest.json", "microscope"),
        "previous-bricks": (HERE.parent/"assembled_eval57/manifest.json", "31146"),
    }[opt.dataset]
    read = lambda path: json.loads(path.read_text(encoding="utf8"))
    models = {name:get_model(name,"candidate") for name in ("v57","v58")}
    strict = {name:read(HERE.parent/folder/"release.json")["strict_gate"]
              for name,folder in [("v57","assembled_part_model57"),("v58","part_shape58")]}
    for name, gate in strict.items():
        assert all(gate[k] >= models[name].gate[k] for k in ("prob","margin"))
    generator = ProposalGenerator()
    comparisons = []
    totals = {}
    for row in read(file)["photos"]:
        if opt.dataset == "development" and row["split"] != "dev":
            continue
        path = file.parent / row["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
        photo = open_local(path)
        refs = row["regions"]
        if opt.dataset == "previous-manual":
            refs = [dict(r, bbox_xyxy_norm=r["bbox_xyxy"], page=r["manual_page"]) for r in refs]
        given = [(r["bbox_xyxy_norm"],cut(photo,r["bbox_xyxy_norm"])) for r in refs]
        original = proposals(photo,generator)
        extra = supplement(photo,original)
        comparisons.append(dict(photo=row["path"], regions=refs, outputs={}))
        for name, model in models.items():
            samples = original if name=="v57" else original+extra
            auto, crops = identify(samples,model,product), identify(given,model,product)
            for box_mode, bounding in [("sam",auto[:len(original)]),("expanded",auto)]:
                if box_mode == "expanded" and name == "v57":
                    continue
                for policy in ("candidate","strict"):
                    key = f"{name}-{box_mode}-{policy}"
                    a,c = (bounding,crops) if policy == "candidate" else (strict_predictions(bounding,strict[name]),strict_predictions(crops,strict[name]))
                    count, hits = measure(refs,a,c,product)
                    comparisons[-1]["outputs"][key] = dict(counts=count, correct_pairs=hits, scene=a, assisted=c)
                    totals.setdefault(key,Counter()).update(count)
    releases = {v:read(HERE.parent/folder/"release.json")["model_sha256"] for v,folder in
                (("v57","assembled_part_model57"),("v58","part_shape58"))}
    fingerprints = {p:hashlib.sha256((HERE/p).read_bytes()).hexdigest() for p in
                    ("protocol.json","scene.py","evaluate_scene.py")}
    payload = dict(dataset=opt.dataset, selected_manual=product, model_sha256=releases,
                   manifest_sha256=hashlib.sha256(file.read_bytes()).hexdigest(), code_sha256=fingerprints,
                   totals=totals, frames=comparisons)
    out = HERE / f"{opt.dataset}-results.json"
    out.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf8")
    print(out.name)
    for key,counts in totals.items():
        print(key, {k:counts[k] for k in ("reviewed","located","id_and_location","correct_manual_candidates","given_box_correct","brick_top_plate","page_offers_total")})


if __name__ == "__main__":
    main()
