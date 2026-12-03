"""Compare all three frozen models on the annotated real multi-assembly development photos."""
import sys
from collections import Counter
import numpy as np
import cv2
import torch
from PIL import Image
from protocol import HERE, MODEL, RESEARCH, digest, read, write
from predict import select
from score51 import overlap


def main():
    source=RESEARCH/"v52_photos"/"records.json"
    scenes=[s for s in read(source) if s["split"]=="dev"]
    assert scenes
    output=HERE/"space-development.json"
    if output.exists():
        raise RuntimeError("Space development comparison already recorded")
    sys.path[:0]=[str(MODEL),str(RESEARCH/"real_v51"),str(RESEARCH/"proposals_v49_native")]
    import runtime52,runtime49
    runtime49.setup(5206)
    new=runtime52.Matcher52()
    base=new.parent
    old_gate=read(RESEARCH/"target_v50_calibrated/frozen.json")["policy"]["gate"]
    reg=runtime49.old.load_selected()[0]
    gen=runtime49.ProposalGenerator(use_sam=True)
    gen.generate.__globals__["HERE"]=HERE
    results=[]
    with torch.inference_mode():
        for scene in scenes:
            image=RESEARCH/scene["image"]
            assert digest(image)==scene["sha256"]
            rgb=np.asarray(Image.open(image).convert("RGB"))
            h,w=rgb.shape[:2]
            rgb=cv2.resize(rgb,(max(1,round(w*640/max(h,w))),max(1,round(h*640/max(h,w)))))
            small=cv2.resize(rgb,(256,256))
            prob=reg.probabilities(torch.from_numpy(small.copy()).permute(2,0,1)[None])[0]
            original=gen.generate(rgb,prob,reg.proposals(small,prob,.5))
            for key in sorted({o["id"] for o in scene["targets"] if o["known_cad"]}):
                truth=[o for o in scene["targets"] if o["id"]==key]
                distractors=[o for o in scene["targets"] if o["id"]!=key]
                templates=[RESEARCH/name for name in truth[0]["templates"]]
                assert templates
                new.bank(key,templates)
                old=base.analyze_proposals(rgb,original,prob,key)
                curr=new.analyze(rgb,original,prob,key)
                row={"scene":scene["id"],"group":scene["group"],"target":key}
                for name,props,scores,index in [
                    ("v50",original,old["v50_scores"],select(old["v50_scores"],old_gate)),
                    ("v51",original,old["scores"],old["index"]),("v52",curr["proposals"],curr["scores"],curr["index"])]:
                    boxes=[np.asarray(p["box"])*[w/256,h/256,w/256,h/256] for p in props]
                    def label(b):
                        if max(overlap(b,np.asarray(t["box"])) for t in truth)>=.5:
                            return "correct"
                        if any(overlap(b,np.asarray(t["box"]))>=.5 for t in distractors):
                            return "annotated_distractor"
                        return "outside_annotated_targets"
                    labels=[label(b) for b in boxes]
                    row[name]=dict(available="correct" in labels,
                        raw=labels[int(np.argmax(scores))] if labels else "empty",
                        final=labels[index] if index is not None else "held")
                results.append(row)
    summary={}
    for name in ("v50","v51","v52"):
        summary[name]=dict(requests=len(results),available=sum(r[name]["available"] for r in results),
            raw=dict(Counter(r[name]["raw"] for r in results)),final=dict(Counter(r[name]["final"] for r in results)))
    write(output,dict(model=digest(MODEL/"frozen.json"),annotations=digest(source),source=digest(HERE/"space_dev.py"),
        role="Development scenes from different capture groups than training; not an independent test. Partial manual annotations.",
        summary=summary,rows=results))
    print(summary)


if __name__=="__main__":
    main()
