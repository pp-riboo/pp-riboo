"""Separate independent joined plate control, with no numbered manual part inventory."""
import hashlib
import json
from evaluate_scene import pairs, strict_predictions
from scene import HERE, ProposalGenerator, cut, get_model, identify, open_local, proposals, supplement


def main():
    directory = HERE.parent/"assembled_photos58"
    manifest = directory/"test-case.json"
    result = {"source_manifest_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest(),"versions":{}}
    rows = json.loads(manifest.read_text(encoding="utf8"))["photos"]
    assert len(rows)==1
    row = rows[0]
    p = directory/row["path"]
    assert hashlib.sha256(p.read_bytes()).hexdigest()==row["sha256"]
    photo = open_local(p)
    labels = row["regions"]
    crops = [(r["bbox_xyxy_norm"],cut(photo,r["bbox_xyxy_norm"])) for r in labels]
    sam = proposals(photo,ProposalGenerator())
    extra = supplement(photo,sam)
    for v, folder in (("v57","assembled_part_model57"),("v58","part_shape58")):
        model = get_model(v,"candidate")
        lock = json.loads((HERE.parent/folder/"release.json").read_text(encoding="utf8"))
        auto = identify(sam if v=="v57" else sam+extra, model,"none")
        assisted = identify(crops,model,"none")
        policies={}
        for key in ("candidate","strict"):
            a,c=(auto,assisted) if key=="candidate" else (strict_predictions(auto,lock["strict_gate"]),strict_predictions(assisted,lock["strict_gate"]))
            located=pairs(labels,a,joint=False)
            correct=pairs(labels,a,joint=True)
            policies[key]=[dict(design=r["design_id"],exact_box=c[i],localized=i in located,
                               auto_match=a[correct[i]] if i in correct else None) for i,r in enumerate(labels)]
        result["versions"][v]=dict(weights=lock["model_sha256"],policies=policies,scene=auto)
        print(v,[(r["design"],r["localized"],bool(r["auto_match"]),r["exact_box"]["top"],r["exact_box"]["design"]) for r in policies["candidate"]])
    (HERE/"joined-plate-results.json").write_text(json.dumps(result,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
