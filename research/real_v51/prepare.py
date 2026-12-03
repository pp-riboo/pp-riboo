"""Extract evidence from public real RGBs. Read labels only after proposing boxes."""
import json
import sys
import time
from pathlib import Path

from runtime51 import (ROOT, RESEARCH, ProposalMatcher51, render_shapes, torch, np,
                       cv2, tensor, runtime49, read, sha)
from common50 import native_pair, bbox, shared, setup, write


def distance(first, second):
    return runtime49.old.overlap(first,second)


def select_sources(source, roles, old):
    chosen = {}
    for key in sorted(roles):
        eligible = [i for i,r in enumerate(source) if r["sequence"]==key and i not in old]
        count = min(len(eligible),4 if roles[key]=="train" else 8)
        chosen[key] = [eligible[min(len(eligible)-1, int((i+.5)*len(eligible)/count))]
                       for i in range(count)]
    return chosen


def main():
    if (ROOT/"data.pt").exists():
        raise RuntimeError("Frozen evidence already exists")
    setup(5101)
    started = time.monotonic()
    prev = RESEARCH/"target_v50"
    source = read(RESEARCH/"alignment_v24/source/real-records.json")
    old = read(prev/"protocol.json")
    roles = old["roles"]
    old_frames = set(old["selected_source_indices"])
    chosen = select_sources(source,roles,old_frames)
    assert len(roles)==120 and all(i not in old_frames for ids in chosen.values() for i in ids)
    template_root = RESEARCH/"alignment_v20"
    template_meta = read(template_root/"source/templates-development.json")["records"]
    bank_path = prev/"banks.pt"
    assert sha(bank_path)==read(prev/"data-frozen.json")["files"]["banks.pt"]
    banks = torch.load(bank_path,weights_only=True,map_location="cpu")
    cases = [(key,i) for key,ids in chosen.items() for i in ids]
    config = dict(seed=5101,source_rows_sha256=sha(RESEARCH/"alignment_v24/source/real-records.json"),
                  roles=roles,source_indices=chosen,reference_bank_sha256=sha(bank_path),
                  prior_v50_frames_excluded=True,actual_proposals=True,
                  target="bbox IoU>=0.5 vs real target silhouette. Different CAD request labels zero.",
                  files={n:sha(ROOT/n) for n in ["runtime51.py","prepare.py"]},
                  v50_freeze=sha(RESEARCH/"target_v50_calibrated/frozen.json"))
    write(ROOT/"source-plan.json",config)
    matcher = ProposalMatcher51(preparing=True)
    for key in roles:
        paths = [(template_root/t["path"]).resolve() for t in template_meta[key]["templates"]
                 if t["roll_quarter_turns"]==0]
        assert len(paths)==72
        matcher.banks[key] = {k:v.cuda() for k,v in banks[key].items()}
        matcher.banks[key]["shape"] = render_shapes(paths)
    train_keys = sorted(k for k,role in roles.items() if role=="train")
    null_keys = [train_keys[int((i+.5)*len(train_keys)/12)] for i in range(12)]
    matcher.null = {key:matcher.banks[key]["z"][::12].contiguous() for key in null_keys}
    torch.save({k:v.cpu().clone() for k,v in matcher.null.items()},ROOT/"null.pt")
    shared.HERE = ROOT
    generator = shared.ProposalGenerator(use_sam=True)
    detector = runtime49.old.load_selected()[0]
    rng = np.random.default_rng(5101)
    rows,features,qualities,original_scores = [],[],[],[]
    cursor = 0
    for pos,(key,index) in enumerate(cases):
        role = roles[key]
        rgb,mask = native_pair(source[index])
        small = cv2.resize(rgb,(256,256))
        prob = detector.probabilities(tensor(small)[None])[0]
        base = detector.proposals(small,prob,.5)
        proposals = generator.generate(rgb,prob,base)
        descriptor = matcher.describe(rgb,proposals,prob)
        gt = bbox(cv2.resize(mask.astype(np.uint8),(256,256),interpolation=cv2.INTER_NEAREST)>0)
        assert gt is not None
        candidates = [k for k in roles if roles[k]==role and
                      sorted(k.split("/")[-1].split("_"))!=sorted(key.split("/")[-1].split("_")) and
                      not torch.allclose(banks[k]["z"][::12],banks[key]["z"][::12],atol=1e-5,rtol=1e-5)]
        alternate = str(rng.choice(candidates))
        for request in [key,alternate]:
            present = request==key
            if descriptor is not None:
                x, scores = matcher.evidence(descriptor,request)
                features.append(x.cpu())
                original_scores.append(scores.cpu())
            quality = [distance(p["box"],gt) if present else 0. for p in proposals]
            qualities.extend(quality)
            rows.append(dict(index=index,source=key,target=request,present=present,role=role,
                             start=cursor,end=cursor+len(quality)))
            cursor += len(quality)
        if pos%40==39:
            print("v51 real photos",pos+1,"/",len(cases),"requests",len(rows),flush=True)
    torch.save(dict(x=torch.cat(features),iou=torch.tensor(qualities),v50=torch.cat(original_scores)), ROOT/"data.pt")
    write(ROOT/"rows.json",rows)
    write(ROOT/"data-lock.json",dict(files={n:sha(ROOT/n) for n in
            ["source-plan.json","runtime51.py","prepare.py","null.pt","rows.json","data.pt"]},
            seconds=time.monotonic()-started,cases=len(cases),requests=len(rows),candidate_rows=cursor))
    print("v51 data ready",len(cases),len(rows),cursor,flush=True)


if __name__=="__main__":
    main()
