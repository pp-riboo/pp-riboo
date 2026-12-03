"""Compare frozen v57 and v54 on the same 17 public catalogue designs and real queries."""
import hashlib
import sys
from PIL import Image
import torch
from acquire import HERE,R,read,write,CATALOG
from infer import PartRecognizer
from train import metrics
sys.path.insert(0,str(R/"parts_transfer_v54"))
import runtime54 as old

@torch.inference_mode()
def run():
    if (HERE/"evaluation.json").exists():raise FileExistsError("Results already recorded")
    locked=read(HERE/"release.json")
    assert all(hashlib.sha256((HERE/n).read_bytes()).hexdigest()==value for n,value in locked["files"].items())
    rows=read(HERE/"manifest.json")
    gallery=[r for r in rows if r["role"]=="cad"]
    tests=[r for r in rows if r["role"] in ("old45","test","additional")]
    recognizer=PartRecognizer()
    new=[]
    for i in range(0,len(tests),24):
        batch=[]
        for r in tests[i:i+24]:
            with Image.open(R/r["root"]/r["path"]) as im:batch.append(im.convert("RGB"))
        new.extend(recognizer.predict_many(batch))
    ck=read(old.HERE/"frozen.json")
    assert all(old.digest(old.HERE/n)==digest for n,digest in ck["files"].items())
    weights=torch.load(old.HERE/"model.pt",map_location="cpu",weights_only=True)
    verifier=old.Verifier(weights["dim"]).cuda().eval()
    verifier.load_state_dict(weights["state"])
    enc=old.prior.Extractor()
    metric,_=old.prior.load_metric()
    g,gs=old.extract(gallery,enc)
    q,qs=old.extract(tests,enc)
    by_part=[[j for j,r in enumerate(gallery) if r["part_id"]==p] for p in CATALOG]
    scores=verifier(old.bank_features(metric,q,qs,g,gs,by_part))
    oi,oa=old.prior.policy(scores,ck["gate"])
    prev=[dict(top_design=CATALOG[int(i)],observed_design=CATALOG[int(i)] if bool(a) else None) for i,a in zip(oi,oa)]
    evidence=[]
    for row,ob,nu in zip(tests,prev,new):
        evidence.append({**row,"v54":ob,"v57":nu})
    groups={"all":list(range(len(tests))),
            "new":[i for i,r in enumerate(tests) if r["role"]=="test"],
            "new_unseen_v54_window":[i for i,r in enumerate(tests) if r["role"]=="test" and not r["baseline_exposure"]],
            "additional_reserved_recording_views":[i for i,r in enumerate(tests) if r["role"]=="additional"],
            "old45":[i for i,r in enumerate(tests) if r["role"]=="old45"]}
    for p in sorted({r["part_id"] for r in tests}):
        groups["design_"+p]=[i for i,r in enumerate(tests) if r["part_id"]==p]
    stats={}
    for name,ids in groups.items():
        subset=[tests[i] for i in ids]
        stats[name]={k:metrics(subset,[dec[i] for i in ids]) for k,dec in [("v54",prev),("v57",new)]}
    # No release decision or calibration is made in the test program.
    write(HERE/"predictions.json",evidence)
    write(HERE/"evaluation.json",dict(physical_photos=len(tests),cad_references=len(gallery),
        trained_on_real_assemblies=False,real_loose_parts=True,frozen_before_test=True,
        v54_gate=ck["gate"],v57_gate=locked["gate"],stats=stats))
    for k in ("all","new","new_unseen_v54_window","old45","design_3023","design_2445"):print(k,stats.get(k))

if __name__=="__main__":run()
