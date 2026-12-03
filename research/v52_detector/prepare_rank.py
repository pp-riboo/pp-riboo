"""Extract target-conditioned training evidence on the deployed candidate sets."""
from collections import Counter, defaultdict
import hashlib
import shutil

from runtime52 import (ROOT, RESEARCH, np, torch, cv2, read, sha, write, Matcher52, setup, tensor, shared)
from runtime51 import render_shapes, runtime49
from data52 import scene_records, read_rgb


def filtered(rows):
    selected=[]
    groups=defaultdict(list)
    for r in rows:
        if r["domain"]=="real_multi_assembly":
            selected.append(r)
        else:
            kind="real" if r["domain"]=="real" else "composite"
            groups[r["split"],r["group"],kind].append(r)
    for (role,_,kind), group in sorted(groups.items()):
        # Photo selection is deterministic and independent of detections and answers.
        ordered=sorted(group,key=lambda r: hashlib.sha256(("52/"+r["id"]).encode()).hexdigest())
        count=1 if role=="train" or kind=="real" else 3
        selected.extend(ordered[:count])
    return selected


def external_banks(m, rows):
    metadata={}
    for r in rows:
        if r["domain"]!="real_multi_assembly":
            continue
        for obj in r["objects"]:
            key=obj["id"]
            if key in metadata:
                continue
            paths=obj.get("templates")
            kind="cad"
            if not paths:
                paths=obj.get("reference")
                kind="photo_reference"
                if isinstance(paths,str):
                    paths=[paths]
            if not paths:
                continue
            assert isinstance(paths,list) and len(paths)>0 and all(isinstance(p,str) for p in paths)
            files=[(RESEARCH/p).resolve() for p in paths]
            assert all(p.is_relative_to(RESEARCH.resolve()) and p.exists() for p in files)
            m.bank(key,files)
            metadata[key]=dict(kind=kind,files=[dict(path=p.relative_to(RESEARCH).as_posix(),sha256=sha(p)) for p in files])
    return metadata


def library(m,rows):
    src=RESEARCH/"target_v50"
    assert sha(src/"banks.pt")==read(src/"data-frozen.json")["files"]["banks.pt"]
    banks=torch.load(src/"banks.pt",weights_only=True,map_location="cpu")
    tm=RESEARCH/"alignment_v20"
    metadata=read(tm/"source/templates-development.json")["records"]
    keys={o["id"] for r in rows if r["domain"]!="real_multi_assembly" for o in r["objects"]}
    for key in sorted(keys):
        paths=[tm/t["path"] for t in metadata[key]["templates"] if t["roll_quarter_turns"]==0]
        m.parent.banks[key]={k:v.cuda() for k,v in banks[key].items()}
        m.parent.banks[key]["shape"]=render_shapes(paths)
    return external_banks(m, rows)


def old_proposals(rgb,reg,generator):
    small=cv2.resize(rgb,(256,256))
    prob=reg.probabilities(tensor(small)[None])[0]
    base=reg.proposals(small,prob,.5)
    _,config_sha=generator._configuration()
    name=shared.pixel_sha256(rgb)+"-"+config_sha+".npz"
    dst=ROOT/"sam-cache"/name
    prev=RESEARCH/"target_v50/sam-cache"/name
    if not dst.exists() and prev.is_file():
        dst.parent.mkdir(exist_ok=True)
        shutil.copyfile(prev,dst)
    return generator.generate(rgb,prob,base),prob


def canonical_box(obj,rec):
    scale=np.array([256/rec["width"],256/rec["height"]]*2)
    return np.array(obj["box"])*scale


def ious(proposals,boxes):
    return np.array([max((shared.box_iou(p["box"],b) for b in boxes),default=0.) for p in proposals],dtype=np.float32)


def alternate(row,ids,allowed,m):
    source=set(v for k in ids for v in k.split("/")[-1].split("_"))
    eligible=[k for k in allowed if not source.intersection(k.split("/")[-1].split("_"))]
    if not eligible:
        return None
    # Pick the visually nearest of a reproducible candidate subset. A disjoint
    # component ID set avoids treating a requested subassembly as entirely absent.
    subs=sorted(eligible,key=lambda k:hashlib.sha256((row["id"]+k).encode()).hexdigest())[:12]
    src=m.parent.banks[ids[0]]["z"][::24]
    scores=[float((src @ m.parent.banks[k]["z"][::24].T).amax(1).mean()) for k in subs]
    return subs[int(np.argmax(scores))]


def main():
    assert not (ROOT/"rank-data-lock.json").exists()
    setup(5202)
    rows=filtered(scene_records())
    assert any(r["domain"]=="real_multi_assembly" and r["split"]=="train" for r in rows)
    m=Matcher52(preparing=True)
    ext=library(m,rows)
    reg=runtime49.old.load_selected()[0]
    generator=shared.ProposalGenerator(use_sam=True)
    shared.HERE=ROOT
    roles=read(RESEARCH/"target_v50/protocol.json")["roles"]
    byrole={r:sorted(k for k in m.parent.banks if roles.get(k)==r) for r in set(roles.values())}
    write(ROOT/"rank-scenes.json",rows)
    write(ROOT/"reference-sources.json",ext)
    out, features, qualities, labels, confusers=[],[],[],[],[]
    cursor=0
    for i,row in enumerate(rows):
        rgb=read_rgb(row)
        if row["domain"]=="real_multi_assembly":
            size=(max(1,round(row["width"]*640/max(row["height"],row["width"]))),
                  max(1,round(row["height"]*640/max(row["height"],row["width"]))))
            rgb=cv2.resize(rgb,size)
        props,prob=old_proposals(rgb,reg,generator)
        with torch.inference_mode():
            full,desc,support=m.describe(rgb,props,prob)
        objects=defaultdict(list)
        for o in row["objects"]:
            objects[o["id"]].append(canonical_box(o,row))
        ids=sorted(k for k in objects if k in m.parent.banks)
        requests=list(ids)
        if requests and row["domain"]!="real_multi_assembly":
            wrong=alternate(row,ids,byrole[row["split"]],m)
            if wrong:
                requests.append(wrong)
        for key in requests:
            truth=ious(full,objects.get(key,[]))
            distractor=ious(full,[b for oid,boxes in objects.items() if oid!=key for b in boxes])
            usable=np.full(len(full),row["exhaustive"],bool) | (truth>=.5) | (distractor>=.5)
            with torch.inference_mode():
                x=m.evidence(desc,support,key).cpu()
            assert len(x)==len(usable)
            features.append(x);qualities.append(torch.from_numpy(truth));labels.append(torch.from_numpy(usable))
            confusers.append(torch.from_numpy(distractor))
            out.append(dict(scene=row["id"],group=row["group"],domain=row["domain"],role=row["split"],key=key,
                present=key in objects,source_type=ext.get(key,{}).get("kind","cad"),start=cursor,end=cursor+len(x),
                base_count=len(props),best_before=float(truth[:len(props)].max(initial=0)),best_after=float(truth.max(initial=0)),
                verified_distractor_candidates=int(((distractor>=.5)&(truth<.5)).sum())))
            cursor+=len(x)
        if (i+1)%25==0:
            print("rank prep",i+1,"/",len(rows),flush=True)
    torch.save(dict(x=torch.cat(features),iou=torch.cat(qualities),usable=torch.cat(labels),other_iou=torch.cat(confusers)),ROOT/"rank-data.pt")
    write(ROOT/"rank-rows.json",out)
    names=["detector.pt","rank-scenes.json","rank-rows.json","rank-data.pt","reference-sources.json","prepare_rank.py"]
    write(ROOT/"rank-data-lock.json",dict(files={n:sha(ROOT/n) for n in names},cases=cursor,scenes=len(rows),
        requests=len(out),requests_by_domain=Counter(r["domain"] for r in out),test_read=False))
    print("rank features READY",len(out),cursor,flush=True)

if __name__=="__main__":
    main()

