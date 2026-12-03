"""Produce frozen part predictions, then measure identity and false correction separately."""
from collections import defaultdict
from runtime import *

V51 = ROOT.parent/"real_v51_data"


def overlap(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))
    y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    return x*y/max(1.,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-x*y)


def native(q,g):
    q=F.normalize(q,dim=-1)
    return torch.stack([(q@F.normalize(r.flatten(0,1),dim=-1).T).amax(-1).mean(-1) for r in g],dim=1)


@torch.inference_mode()
def infer():
    assert not (ROOT/"predictions.json").exists()
    assert (ROOT/"additional-test.json").is_file()
    m,gate=load_metric()
    ext=Extractor()
    test=catalog("test")
    parts=sorted({r["part_id"] for r in test})
    gallery=[features_for([r for r in test if r["part_id"]==p and r["domain"]=="render"],ext).cuda() for p in parts]
    rows=[r for r in test if r["domain"]=="photo"]
    query=features_for(rows,ext).cuda()
    plain=native(query,gallery)
    learned=lookup(m,query,gallery)
    predicted=[dict(photo=r["sha256"],path=r["root"]+"/"+r["path"],role="old" if r["root"]==CORPUS.name else "fresh",
                    candidates=parts,scores=s.tolist(),frozen_feature_scores=b.tolist()) for r,s,b in zip(rows,learned,plain)]
    original=read(V51/"part-predictions.json")
    probe_protocol=read(V51/"part-diagnostic-lock.json")
    assert original["protocol_sha256"]==digest(V51/"part-diagnostic-lock.json")
    raw={}
    for row in original["rows"]:
        if row["id"] in raw: assert raw[row["id"]]==row["boxes"]
        raw[row["id"]]=row["boxes"]
    references=read(V51/"part-references.json")["files"]
    probe_parts=sorted({r["part"] for r in references})
    probe_gallery=[]
    for p in probe_parts:
        refs=[dict(r,root=V51.name) for r in references if r["part"]==p]
        probe_gallery.append(features_for(refs,ext).cuda())
    probe=[]
    for pic in sorted(raw):
        info=next(r for r in probe_protocol["inputs"] if r["id"]==pic)
        path=V51/info["image"]
        assert digest(path)==info["sha256"]
        rgb=np.asarray(Image.open(path).convert("RGB"))
        rect,valid=isolated(rgb)
        boxes=raw[pic]
        idx=max(range(len(boxes)),key=lambda i:overlap(rect,boxes[i])) if boxes and valid else None
        if idx is not None:
            b=boxes[idx]
            h,w=rgb.shape[:2]
            x,y=max(0,int(b[0])),max(0,int(b[1]))
            X,Y=min(w,int(np.ceil(b[2]))),min(h,int(np.ceil(b[3])))
            rgb=rgb[y:Y,x:X]
        scores=lookup(m,ext.features(canvas(rgb)[None]).cuda(),probe_gallery)[0]
        probe.append(dict(photo=pic,candidates=probe_parts,index=idx,selected_box=boxes[idx] if idx is not None else None,
                          scores=scores.tolist()))
    write(ROOT/"predictions.json",dict(freeze_sha256=digest(ROOT/"frozen.json"),test_catalog=predicted,probe=probe,
                                        previous_predictions_sha256=digest(V51/"part-predictions.json"),
                                        eval_code=digest(Path(__file__)),extra_test=digest(ROOT/"additional-test.json")))


def score_group(rows,truth,gate):
    count=len(rows)
    if not count: return {}
    names=rows[0]["candidates"]
    assert all(r["candidates"]==names for r in rows)
    s=torch.tensor([r["scores"] for r in rows])
    t=torch.tensor([names.index(truth[r["photo"]]) for r in rows])
    idx,accept=policy(s,gate)
    if "index" in rows[0]:
        accept &= torch.tensor([r["index"] is not None for r in rows])
    identified=(idx==t)
    positive_score=s.gather(1,t[:,None])
    pairwins=float(((positive_score>s).sum()+.5*((positive_score==s).sum()-count)).item())
    unknown=s.clone()
    unknown.scatter_(1,t[:,None],-3.)
    _,offer=policy(unknown,gate)
    results=dict(photos=count,catalog_ids=len(names),closed_top1=int(identified.sum()),correct_id_accepted=int((identified&accept).sum()),
                 wrong_id_accepted=int((~identified&accept).sum()),held=int((~accept).sum()),
                 wrong_alert_when_expected_is_correct=int((~identified&accept).sum()),
                 different_expected_requests=count*(len(names)-1),
                 different_expected_correct_actual_id=int((identified&accept).sum())*(len(names)-1),
                 wrong_expected_id_accepted_as_match=int((~identified&accept).sum()),paired_score_wins=pairwins,
                 catalog_without_actual_id_accepts=int(offer.sum()))
    if "frozen_feature_scores" in rows[0]:
        p=torch.tensor([r["frozen_feature_scores"] for r in rows]).argmax(1)
        results["same_features_no_training_closed_top1"]=int((p==t).sum())
    return results


def score():
    frozen=read(ROOT/"predictions.json")
    assert frozen["freeze_sha256"]==digest(ROOT/"frozen.json")
    assert frozen["eval_code"]==digest(Path(__file__))
    gate=read(ROOT/"frozen.json")["gate"]
    gt={r["sha256"]:r["part_id"] for r in catalog("test") if r["domain"]=="photo"}
    results={group:score_group([r for r in frozen["test_catalog"] if r["role"]==group],gt,gate)
             for group in ["old","fresh"]}
    proto={r["id"]:r for r in read(V51/"part-diagnostic-lock.json")["labels"]}
    probe=frozen["probe"]
    truth={i:r["verified_part"] for i,r in proto.items()}
    results["raw_probe"]=score_group(probe,truth,gate)
    old=read(V51/"part-results.json")["by_method"]
    comparisons={v:{k:old[v][k] for k in ("photos","identity_top1","correct_localized","held_on_present","wrong_location_on_present",
                                                "absent_requests","false_accept_absent","paired_score_wins")} for v in ("v50","v51")}
    right=wrong=held=located=0
    for r in probe:
        idx,allowed=policy(torch.tensor([r["scores"]]),gate)
        box=r["selected_box"]
        good=box is not None and overlap(box,proto[r["photo"]]["box"])>=.5
        located+=int(good)
        choice=r["candidates"][int(idx)] if bool(allowed[0]) and box is not None else None
        if choice!=truth[r["photo"]]: held+=1
        elif good: right+=1
        else: wrong+=1
    r=results["raw_probe"]
    comparisons["v52"]=dict(photos=len(probe),identity_top1=r["closed_top1"],correct_localized=right,held_on_present=held,
        wrong_location_on_present=wrong,absent_requests=r["different_expected_requests"],false_accept_absent=r["wrong_expected_id_accepted_as_match"],
        paired_score_wins=r["paired_score_wins"],single_box_correct_before_part_judgment=located)
    write(ROOT/"comparison.json",dict(groups=results,matched_legacy_probe=comparisons,measurement="isolated part ID or mismatched expected-ID request; no physical substituted part in an assembly",
                   model=digest(ROOT/"frozen.json"),results_sha256=digest(ROOT/"predictions.json"),test_retuning=False,app_applied=False))
    print(json.dumps(results),json.dumps(comparisons))


if __name__=="__main__":
    (infer if sys.argv[1]=="infer" else score)()
