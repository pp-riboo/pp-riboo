"""Supplemental same-source household test, requested after both models were locked."""
import argparse
from evaluate import aggregate, check_lock, predict
from router import HERE, R, digest, read, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    check_lock()
    ext = R/"category_v55_deskcheck"
    lock = digest(ext/"frozen.json")
    frozen = read(ext/"frozen.json")
    assert digest(ext/"inputs.json")==frozen["files"]["inputs.json"]
    pred_file = HERE/"desk-predictions.json"
    records = read(ext/"inputs.json")
    if not pred_file.exists() and not args.verify:
        predict(records,lock,ext,pred_file)
    pred = read(pred_file)
    assert pred["external_lock"]==lock and pred["model_lock"]==digest(HERE/"frozen.json")
    assert digest(ext/"labels.json")==frozen["files"]["labels.json"]
    labels = {r["id"]:r for r in read(ext/"labels.json")}
    ids = [r["id"] for r in records]
    assert set(ids)==set(labels) and ids==[r["id"] for r in pred["rows"]] and len(ids)==len(labels)
    assert all(digest(ext/r["image"])==r["sha256"] for r in records)
    dropped = {r["id"] for r in pred["near_training"]}
    rows = [r for r in pred["rows"] if r["id"] not in dropped]
    summary = aggregate(rows,labels)
    for max_area in (.1,.2):
        subset = [r for r in rows if labels[r["id"]]["clutter"] and labels[r["id"]]["area_fraction"]<=max_area]
        summary[f"clutter_small_including_multiple_{max_area}"] = dict(
            photos=len(subset),confirmed={arm:sum(r["arms"][arm]["decision"]==1 for r in subset) for arm in summary["metrics"]})
    result = dict(predictions_sha256=digest(pred_file),external_lock=lock,excluded_near_duplicates=sorted(dropped),**summary)
    output = HERE/"desk-evaluation.json"
    if args.verify:
        assert read(output)==result
    else:
        write_json(output,result)
    print({name:m["accepted_correct"] for name,m in summary["metrics"].items()})


if __name__=="__main__":
    main()
