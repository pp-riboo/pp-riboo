"""Run frozen part models on complete camera photos, then score against marked instances."""
import argparse
from collections import Counter
import hashlib
import json

from lookup import (HERE, RESEARCH, ProposalGenerator, box_iou, cut, load_recognizer,
                    manual, open_local, proposals)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("edition",choices=("loose","loose-candidate","adapted-strict","adapted-candidate"))
    p.add_argument("dataset",choices=("microscope","two-bricks"))
    args=p.parse_args()
    model=load_recognizer(args.edition)
    under_microscope=args.dataset=="microscope"
    source=RESEARCH/("manual_real_v57" if under_microscope else "assembled_eval57")
    product="microscope" if under_microscope else "31146"
    rows=json.loads((source/"manifest.json").read_text("utf-8"))["photos"]
    sam=ProposalGenerator()
    results=[]
    counts=Counter()
    for r in rows:
        path=source/r["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r["sha256"]
        photo=open_local(path)
        props=proposals(photo,sam)
        def infer(crops):
            pred=model.predict_many(crops)
            for q in pred:
                refs=manual(q["observed_design"],product)
                q["pages"]=sorted({v["manual_page" if under_microscope else "pdf_page"] for v in refs})
            return pred
        predictions=[dict(bbox=b,**q) for (b,_),q in zip(props,infer([i for _,i in props]))]
        boxkey="bbox_xyxy" if under_microscope else "bbox_xyxy_norm"
        boxes=[region[boxkey] for region in r["regions"]]
        assisted=infer([cut(photo,b) for b in boxes])
        counts["proposed"]+=len(props)
        counts["accepted"]+=sum(q["observed_design"] is not None for q in predictions)
        counts["with_pages"]+=sum(bool(q["pages"]) for q in predictions)
        details=[]
        unconfirmed={i for i,q in enumerate(predictions) if q["pages"]}
        for region,b,c in zip(r["regions"],boxes,assisted):
            truth=region["design_id"]
            expected_page=region["manual_page"] if under_microscope else 39
            hits=[i for i,q in enumerate(predictions) if box_iou(b,q["bbox"])>=.5]
            correct=[i for i in hits if predictions[i]["observed_design"]==truth]
            linked=[i for i in correct if expected_page in predictions[i]["pages"]]
            unconfirmed-=set(linked)
            counts["reviewed"]+=1
            counts["supported"]+=truth in model.ids
            counts["localized"]+=bool(hits)
            counts["correct_auto"]+=bool(correct)
            counts["correct_link_at_region"]+=bool(linked)
            counts["correct_assisted"]+=c["observed_design"]==truth
            counts["wrong_assisted"]+=c["observed_design"] not in (None,truth)
            counts["abstain_assisted"]+=c["observed_design"] is None
            details.append(dict(truth=truth,box=b,expected_page=expected_page,verified_proposals=linked,
                                correct_candidates=correct,assisted_prediction=c))
        counts["page_offers_without_marked_confirmation"]+=len(unconfirmed)
        results.append(dict(photo=r["path"],automatic=predictions,regions=details))
    name=f"{args.dataset}-{args.edition}.json"
    (HERE/name).write_text(json.dumps(dict(dataset=args.dataset,model=args.edition,booklet=product,counts=counts,
        note="Two-bricks has no booklet; 31146 page references are shape-occurrence lookups in a separately selected product. Partial annotations; unconfirmed page offers are not necessarily errors.",
        results=results),allow_nan=False,indent=2),encoding="utf-8")
    print(name,dict(counts))


if __name__=="__main__":
    main()
