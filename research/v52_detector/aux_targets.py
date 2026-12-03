"""Training-only identity supervision when the proposal generator misses annotated assemblies."""
from collections import defaultdict
from runtime52 import (ROOT, RESEARCH, np, torch, cv2, write, sha, setup, Matcher52,
                       center_support, pyramid, tensor, shared)
from runtime51 import runtime49
from data52 import read_rgb, PHOTO_MANIFEST, read
from prepare_rank import external_banks, old_proposals, ious, canonical_box


def jittered_boxes(row,prob):
    proposals=[]
    for obj in row["objects"]:
        box=canonical_box(obj,row)
        wh=box[2:]-box[:2]
        for dx,dy,scale in [(0,0,1),(-.08,.06,1.10),(.07,-.07,.90)]:
            center=(box[:2]+box[2:])/2+wh*np.array([dx,dy])
            b=np.clip(np.r_[center-wh*scale/2,center+wh*scale/2],0,256)
            x1,y1=np.floor(b[:2]).astype(int);x2,y2=np.ceil(b[2:]).astype(int)
            mask=np.zeros((256,256),bool)
            sub=prob[y1:y2,x1:x2]>=.35
            mask[y1:y2,x1:x2]=sub if sub.mean()>=.15 else True
            proposals.append(dict(box=b.tolist(),mask=mask,source="training_only_annotated_crop"))
    return proposals


def main():
    assert not (ROOT/"aux-lock.json").exists()
    setup(5204)
    # Filter roles BEFORE decoding images, loading CADs, or reading any labels for this branch.
    train=[r for r in read(PHOTO_MANIFEST) if r["split"]=="train"]
    rows=[dict(domain="real_multi_assembly",objects=r["targets"],**{k:r[k] for k in ("id","group","width","height","image","sha256")}) for r in train]
    m=Matcher52(preparing=True)
    ext=external_banks(m,rows)
    reg=runtime49.old.load_selected()[0]
    gen=shared.ProposalGenerator(use_sam=True);shared.HERE=ROOT
    output=[];xs=[];quality=[];allowed=[];other=[];cursor=0
    for row in rows:
        assert sha(RESEARCH/row["image"])==row["sha256"]
        rgb=read_rgb(row);h,w=rgb.shape[:2]
        rgb=cv2.resize(rgb,(max(1,round(w*640/max(w,h))),max(1,round(h*640/max(w,h)))))
        old,prob=old_proposals(rgb,reg,gen)
        small=cv2.resize(rgb,(256,256))
        from runtime52 import dense_candidates
        with torch.inference_mode():
            raw=m.detector(*pyramid(m.parent.query,tensor(small)[None].cuda()))[0]
            deployed=dense_candidates(raw,old,prob)
            auxiliary=jittered_boxes(row,prob)
            complete=deployed+auxiliary
            desc=m.parent.describe(rgb,complete,prob)
            support=center_support(raw,complete)
            objects=defaultdict(list)
            for obj in row["objects"]:
                objects[obj["id"]].append(canonical_box(obj,row))
            for key in sorted(set(objects)&set(ext)):
                q=ious(auxiliary,objects[key])
                d=ious(auxiliary,[box for name,boxes in objects.items() if name!=key for box in boxes])
                x=m.evidence(desc,support,key)[len(deployed):].cpu()
                valid=(q>=.5)|(d>=.5)
                xs.append(x);quality.append(torch.from_numpy(q));other.append(torch.from_numpy(d));allowed.append(torch.from_numpy(valid))
                output.append(dict(scene="aux-"+row["id"],group=row["group"],domain="training_only_manual_crop",role="train",key=key,
                         present=True,source_type=ext[key]["kind"],start=cursor,end=cursor+len(q),base_count=0,
                         best_before=0.,best_after=float(q.max()),verified_distractor_candidates=int(((q<.5)&(d>=.5)).sum())))
                cursor+=len(q)
    assert output and all(r["best_after"]>=.99 for r in output)
    torch.save(dict(x=torch.cat(xs),iou=torch.cat(quality),other_iou=torch.cat(other),usable=torch.cat(allowed)),ROOT/"aux-data.pt")
    write(ROOT/"aux-rows.json",output)
    names=["aux-data.pt","aux-rows.json","aux_targets.py"]
    write(ROOT/"aux-lock.json",dict(files={n:sha(ROOT/n) for n in names},source_sha256=sha(PHOTO_MANIFEST),
           source_photos=len(rows),requests=len(output),candidate_requests=cursor,train_only=True,used_for_proposal_coverage=False))
    print("train-only annotated identity crops",len(output),cursor,flush=True)

if __name__=="__main__":
    main()

