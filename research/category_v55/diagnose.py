"""Development-only breakdown by source and object size on the same full photographs."""
from collections import defaultdict

import torch
from router import HERE, load_head, predict_probs, read, route, write_json


@torch.inference_mode()
def main():
    rows = read(HERE/"manifest.json")["rows"]
    cache = torch.load(HERE/"features.pt",map_location="cuda",weights_only=True)
    samples = [i for i,r in enumerate(rows) if r["split"]=="dev" and r["bbox"]]
    views,linear,tuned = [cache[k][samples].float() for k in ("views","linear","tuned")]
    paired = load_head("cuda")
    whole = load_head("cuda","whole")
    predictions = dict(v54_tuned=route(tuned.softmax(1)),v54_linear=route(linear.softmax(1)),
        v55_whole=route(predict_probs(whole,views,linear,tuned)),v55=route(predict_probs(paired,views,linear,tuned)))
    _,local,_ = paired(views)
    targets = cache["positives"][samples]
    best_matched = targets.gather(1,local.argmax(1,keepdim=True))[:,0].tolist()
    categories = defaultdict(list)
    for j,i in enumerate(samples):
        row = rows[i]
        x,y,x1,y1 = row["bbox"]
        categories[row["source"]].append(j)
        area = (x1-x)*(y1-y)
        categories["at_most_10_percent" if area<=.10 else "above_10_percent"].append(j)
    results = {}
    for group, which in categories.items():
        results[group] = dict(n=len(which),selected_window_among_good_annotated_windows=sum(best_matched[j] for j in which),
            any_good_window=int(targets[which].any(1).sum()),
            lego_confirmed={arm:int((values[which]==1).sum()) for arm,values in predictions.items()})
    write_json(HERE/"development-breakdown.json",results)
    print(results)


if __name__ == "__main__":
    main()
