"""Audit where the frozen probability mix changes the LEGO decision; no fitting."""
from statistics import median
from router import HERE, R, read, write_json


def explain(prefix, ext):
    evaluation = read(HERE/(prefix+"evaluation.json"))
    omitted = set(evaluation["excluded_near_duplicates"])
    rows = [r for r in read(HERE/(prefix+"predictions.json"))["rows"] if r["id"] not in omitted]
    truth = {r["id"]:r["label"] for r in read(R/ext/"labels.json")}
    result = {}
    for name in ("origami","lego","other"):
        selected = [r["arms"] for r in rows if truth[r["id"]]==name]
        if not selected:
            continue
        combined = [a["v55"]["prob"][1] for a in selected]
        branch = [(p-.15*a["v54_linear"]["prob"][1]-.15*a["v54_tuned"]["prob"][1])/.70
                  for p,a in zip(combined,selected,strict=True)]
        result[name] = dict(n=len(branch),paired_head_lego_median=round(median(branch),4),
            combined_lego_median=round(median(combined),4),
            lego_above_gate_head_only=sum(p>=.70 for p in branch),lego_above_gate_combined=sum(p>=.70 for p in combined),
            changed_from_confident_lego_to_hold=sum(p>=.70 and a["v55"]["decision"]==3 for p,a in zip(branch,selected)),
            changed_to_confident_lego=sum(p<.70 and a["v55"]["decision"]==1 for p,a in zip(branch,selected)))
    return result


if __name__=="__main__":
    report = {}
    for name, prefix, ext in (("primary","","category_v55_eval"),("mobilebrick","scene-","category_v55_scenecheck"),
                             ("household","desk-","category_v55_deskcheck")):
        if (HERE/(prefix+"evaluation.json")).exists():
            report[name] = explain(prefix,ext)
    write_json(HERE/"decision-diagnosis.json",report)
    print(report)
