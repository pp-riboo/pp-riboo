"""Check fixed-time references with the already trained network and thresholds."""
import hashlib
import json
import torch
from train import HERE, SlotVerifier, inputs, metric, photo_difference, read


@torch.inference_mode()
def main():
    policy=read(HERE/"frozen.json")
    assert hashlib.sha256((HERE/"model.pt").read_bytes()).hexdigest()==policy["weights_sha256"]
    rows=read(HERE/"fixed-holdout-inputs.json")
    assert len(rows)==6 and all("reference" in r for r in rows)
    ck=torch.load(HERE/"model.pt",map_location="cuda",weights_only=True)
    net=SlotVerifier().cuda().eval()
    net.load_state_dict(ck["state"])
    a,b,y,ids=inputs(rows)
    scores=net(a,b).sigmoid()
    baselines=photo_difference(a,b)
    result=dict(protocol="Use exactly 1 second before the published target-present timestamp for every event; no choice/filter by similarity and no exclusions. Same station and removal episodes as initial diagnostic; weights and thresholds unchanged.",
                fitted=metric(scores,y,policy["cutoff"]),baseline=metric(baselines,y,policy["baseline_cutoff"]),
                scores=[dict(event=k,missing=bool(label),score=float(s),pixel_difference=float(d))
                        for k,label,s,d in zip(ids,y,scores,baselines)])
    (HERE/"fixed-holdout-results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(result["fitted"],result["baseline"])


if __name__=="__main__":
    main()
