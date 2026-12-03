"""First predict blindly, then score on marked regions from photographs of physical assemblies."""
import hashlib
import json
from collections import Counter
from lookup import HERE, RESEARCH, PartRecognizer, ProposalGenerator, box_iou, cut, manual, open_local, recognize_scene


def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")


def with_pages(predictions):
    return [dict(p, page_candidates=sorted({r["manual_page"] for r in manual(p["observed_design"],"microscope")}))
            for p in predictions]


def main():
    source=RESEARCH/"manual_real_v57"
    records=json.loads((source/"manifest.json").read_text("utf-8"))["photos"]
    model=PartRecognizer()
    sam=ProposalGenerator()
    answers=[]
    for row in records:
        path=source/row["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row["sha256"]
        photo=open_local(path)
        whole=model.predict(photo)
        scene=recognize_scene(photo,model,sam)
        # Separate conditional diagnostic: a person already supplied the crop coordinates.
        boxes=[r["bbox_xyxy"] for r in row["regions"]]
        assisted=model.predict_many([cut(photo,b) for b in boxes])
        answers.append(dict(path=row["path"],whole=with_pages([whole])[0],
                            proposals=with_pages(scene),assisted=with_pages(assisted)))
    dump(HERE/"microscope-predictions.json",answers)
    totals=Counter()
    details=[]
    for record,answer in zip(records,answers):
        for r,with_crop in zip(record["regions"],answer["assisted"]):
            design=r["design_id"]
            eligible=design in model.ids
            overlapping=[p for p in answer["proposals"] if box_iou(p["bbox"],r["bbox_xyxy"])>=.5]
            accepted=next((p for p in sorted(overlapping,key=lambda p:-p["probability"])
                           if p["observed_design"]==design),None)
            auto_page=bool(accepted and r["manual_page"] in accepted["page_candidates"])
            assisted_page=with_crop["observed_design"]==design and r["manual_page"] in with_crop["page_candidates"]
            totals["labeled_instances"]+=1
            totals["supported"]+=int(eligible)
            totals["unsupported"]+=int(not eligible)
            totals["localized_supported"]+=int(eligible and bool(overlapping))
            totals["auto_id_and_location_correct"]+=int(accepted is not None)
            totals["auto_correct_manual_page_present"]+=int(auto_page)
            totals["assisted_correct"]+=int(with_crop["observed_design"]==design)
            totals["assisted_abstained"]+=int(with_crop["observed_design"] is None)
            totals["assisted_wrong"]+=int(with_crop["observed_design"] not in (design,None))
            totals["assisted_correct_manual_page_present"]+=int(assisted_page)
            details.append(dict(photo=answer["path"],truth=design,expected_page=r["manual_page"],
                                box=r["bbox_xyxy"],supported=eligible,auto_localized=bool(overlapping),
                                auto_correct=accepted is not None,assisted=with_crop["observed_design"],
                                correct_page_in_auto_candidates=auto_page,
                                correct_page_in_assisted_candidates=assisted_page))
    # Part annotations are partial: unmatched proposals cannot all be called false positives.
    totals["total_proposals"]=sum(len(a["proposals"]) for a in answers)
    totals["accepted_proposals"]=sum(bool(p["observed_design"]) for a in answers for p in a["proposals"])
    totals["accepted_unmatched_or_ambiguous"]=sum(
        1 for a,row in zip(answers,records) for p in a["proposals"] if p["observed_design"] and
        not any(box_iou(p["bbox"],r["bbox_xyxy"])>=.5 and r["design_id"]==p["observed_design"] for r in row["regions"]))
    dump(HERE/"microscope-results.json",dict(photos=len(records),totals=totals,details=details,
        cutoff_source="frozen parts_real_v57 development policy",area_match="bounding-box IoU >= 0.5",
        scope="partial annotations; correct returned page is an inclusion measure, not unique page identification"))
    print(dict(totals))


if __name__=="__main__":
    main()
