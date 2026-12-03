"""Use individually reviewed training photos of loose bricks as absent-assembly requests."""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace
from runtime51 import ROOT, RESEARCH, ProposalMatcher51, torch, read, sha, render_shapes, tensor, cv2, np, Image, runtime49
from common50 import shared, setup, write


def main(manifest,holdout):
    if (ROOT/("most-holdout.json" if holdout else "extra.pt")).exists():
        raise RuntimeError("External evidence already exists")
    setup(5103)
    source_root=RESEARCH/"real_v51_data"
    source_path=(source_root/manifest).resolve()
    assert source_path.is_relative_to(source_root)
    payload=read(source_path)
    subset = "holdout" if holdout else "train"
    rows=payload
    assert isinstance(rows,list) and rows and all(r["role"]==subset for r in rows)
    plan=read(ROOT/"source-plan.json")
    template_root=RESEARCH/"alignment_v20"
    meta=read(template_root/"source/templates-development.json")["records"]
    refs=torch.load(RESEARCH/"target_v50/banks.pt",weights_only=True)
    matcher=ProposalMatcher51(preparing=not holdout)
    matcher.null=torch.load(ROOT/"null.pt",weights_only=True,map_location="cuda")
    # Three project training assemblies whose identifiers enumerate three distinct components.
    keys=["train/0770_0013_0342","train/1995_8577_8911","train/2492_8721_9282"]
    baseline49=runtime49.ProposalMatcher49(load_policy=True) if holdout else None
    for key in keys:
        assert plan["roles"][key]=="train"
        matcher.banks[key]={k:v.cuda() for k,v in refs[key].items()}
        paths=[(template_root/t["path"]).resolve() for t in meta[key]["templates"] if t["roll_quarter_turns"]==0]
        matcher.banks[key]["shape"]=render_shapes(paths)
        if holdout:
            baseline49.bank(key,paths)
    shared.HERE=ROOT
    generator=shared.ProposalGenerator(use_sam=True)
    detector=runtime49.old.load_selected()[0]
    x,old,newrows=[],[],[]
    total=0
    for i,row in enumerate(rows):
        assert row["role"]==subset and row["verified_loose_only"] is True
        path=(RESEARCH/row["path"]).resolve()
        assert path.is_relative_to(source_root) and sha(path)==row["sha256"]
        with Image.open(path) as image:
            rgb=np.asarray(image.convert("RGB"))
        h,w=rgb.shape[:2]
        rgb=cv2.resize(rgb,(round(w*640/max(w,h)),round(h*640/max(w,h))))
        small=cv2.resize(rgb,(256,256))
        prob=detector.probabilities(tensor(small)[None])[0]
        base=detector.proposals(small,prob,.5)
        props=generator.generate(rgb,prob,base)
        descriptor=matcher.describe(rgb,props,prob)
        for key in keys:
            if holdout:
                lock=read(ROOT/"frozen.json")
                baseline49.generator=SimpleNamespace(generate=lambda *args:props)
                old49=baseline49.analyze(rgb,base,prob,key)
                current=matcher.analyze_proposals(rgb,props,prob,key)
                v50_score=max(current["v50_scores"],default=-1)
                newrows.append(dict(photo=row["path"],target=key,
                    v49=old49["index"] is not None,v50=v50_score>=lock["policy"]["v50_original_gate"],
                    v50_control=v50_score>=lock["policy"]["v50_control_gate"],
                    v51=current["index"] is not None,v51_top=max(current["scores"],default=-1)))
                continue
            if descriptor is not None:
                evidence,parent_scores=matcher.evidence(descriptor,key)
                x.append(evidence.cpu());old.append(parent_scores.cpu())
            newrows.append(dict(index=i,source=row["path"],target=key,present=False,role="train",
                                domain="most_tagged_verified_loose_bricks",start=total,end=total+len(props)))
            total+=len(props)
    if holdout:
        methods=["v49","v50","v50_control","v51"]
        result=dict(cases=len(rows),requests=len(newrows),rows=newrows,
            false_accepts={m:sum(r[m] for r in newrows) for m in methods},
            photos_with_at_least_one_false_accept={m:len({r["photo"] for r in newrows if r[m]}) for m in methods},
            source_manifest_sha256=sha(source_path),model_freeze_sha256=sha(ROOT/"frozen.json"),
            used_for_training_or_calibration=False)
        write(ROOT/"most-holdout.json",result)
        print("MOST holdout",result["false_accepts"],flush=True)
        return
    torch.save(dict(x=torch.cat(x),iou=torch.zeros(total),v50=torch.cat(old)),ROOT/"extra.pt")
    write(ROOT/"extra-rows.json",newrows)
    write(ROOT/"extra-usage.json",dict(source_manifest=source_path.relative_to(RESEARCH).as_posix(),
          manifest_sha256=sha(source_path),verified_photos=len(rows),requests=len(newrows),candidate_rows=total,
          assembly_absence_only=True,known_assembly_targets=keys,source_sha256=sha(Path(__file__))))
    print("real distractor photos",len(rows),"genuine multi-assembly-negative requests",len(newrows),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("manifest")
    parser.add_argument("--holdout",action="store_true")
    args=parser.parse_args()
    main(args.manifest,args.holdout)
