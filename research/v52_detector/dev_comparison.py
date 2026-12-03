"""Post-training ablations on source-development scenes without changing any policy."""
from collections import Counter
from runtime52 import ROOT, RESEARCH, read, write, sha, torch, np, Ranker
from runtime51 import EvidenceHead, scene_contrasts
from train_rank import metrics


def main():
    freeze=read(ROOT/"frozen.json")
    assert sha(ROOT/"rank.pt")==freeze["files"]["rank.pt"]
    data=torch.load(ROOT/"rank-data.pt",map_location="cpu",weights_only=True)
    rows=read(ROOT/"rank-rows.json")
    x=data["x"]
    parent=RESEARCH/"real_v51"
    lock51=read(parent/"frozen.json")
    assert sha(parent/"model.pt")==lock51["files"]["model.pt"]
    model51=EvidenceHead(48).eval()
    model51.load_state_dict(torch.load(parent/"model.pt",map_location="cpu",weights_only=True)["state"])
    model52=Ranker().eval()
    model52.load_state_dict(torch.load(ROOT/"rank.pt",map_location="cpu",weights_only=True)["state"])
    methods={m:np.zeros(len(x)) for m in ("v50","v51","v52_legacy","v52")}
    torch.set_num_threads(1)
    with torch.inference_mode():
        methods["v50"]=x[:,0].sigmoid().numpy()
        methods["v52"]=model52(x).sigmoid().numpy()
        for r in rows:
            begin,end=r["start"],r["start"]+r["base_count"]
            r["quality"]=data["iou"][begin:r["end"]].numpy()
            if end==begin:continue
            a=x[begin:end]
            prefix=torch.cat((a[:,:15],scene_contrasts(a[:,:15]),a[:,45:]),dim=1)
            methods["v51"][begin:end]=model51(prefix[:,:48]).sigmoid().numpy()
            methods["v52_legacy"][begin:end]=model52(prefix).sigmoid().numpy()
    gates=dict(v50=read(RESEARCH/"target_v50_calibrated/frozen.json")["policy"]["gate"],v51=lock51["policy"]["gate"],
               v52_legacy=freeze["policy"]["gate"],v52=freeze["policy"]["gate"])
    output={}
    for role in ("train","selection","calibration"):
        group=[r for r in rows if r["role"]==role and r["domain"]=="real_multi_assembly"]
        if group:
            output["original_multiassembly_"+role]={m:metrics(group,scores,gates[m],m!="v52") for m,scores in methods.items()}
        group=[r for r in rows if r["role"]==role]
        output["all_"+role]={m:metrics(group,scores,gates[m],m!="v52") for m,scores in methods.items()}
    write(ROOT/"development-comparison.json",dict(summary=output,model_sha256=sha(ROOT/"frozen.json"),training_only_crops_excluded=True,
          expected_target_scope="annotated instance box only; sparse origin scenes can contain unidentified distractors",test_read=False))
    print(output["original_multiassembly_selection"],flush=True)

if __name__=="__main__":
    main()

