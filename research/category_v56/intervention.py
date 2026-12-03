"""Compare real removals and artificial occlusions separately at the frozen operating point."""
from statistics import mean, median
import torch

from score import ARMS,EXTERNAL,Inference,small,verify_lock
from network import HERE,R,GRID,SIZE,digest,frame_transform,previous,read,read_image,route,write_json
from occlusion import rectangles,remove_patch


def outcomes(p):
    return dict(p=float(p[1]),decision=int(route(p[None])[0]))


def change(rows, fields):
    result={}
    for arm in ARMS:
        original=[r["arms"][arm][fields[0]] for r in rows]
        changed=[r["arms"][arm][fields[1]] for r in rows]
        deltas=[a["p"]-b["p"] for a,b in zip(original,changed,strict=True)]
        result[arm]=dict(n=len(rows),before=mean(v["p"] for v in original) if rows else None,
            after=mean(v["p"] for v in changed) if rows else None,mean_drop=mean(deltas) if rows else None,
            median_drop=median(deltas) if rows else None,count_drop=sum(d>.0001 for d in deltas),
            count_drop_at_least_point1=sum(d>=.10 for d in deltas),
            before_confirmed=sum(a["decision"]==1 for a in original),after_confirmed=sum(b["decision"]==1 for b in changed),
            after_as_origami=sum(b["decision"]==0 for b in changed),after_as_other=sum(b["decision"]==2 for b in changed),
            after_held=sum(b["decision"]==3 for b in changed),
            lego_then_other=sum(a["decision"]==1 and b["decision"]==2 for a,b in zip(original,changed)),
            confirmations_revoked=sum(a["decision"]==1 and b["decision"]!=1 for a,b in zip(original,changed)))
    return result


@torch.inference_mode()
def evidence_positions(engine,images):
    first,middle,valid,prior=engine.extractor.batch(images)
    views,_,_,_=engine.extractor.encoder.batch(images)
    _,old_heat,_=engine.extractor.old(views)
    points={a:[] for a in ARMS}
    for j in old_heat.argmax(1).tolist():
        x,y,x1,y1=previous.WINDOWS[j+1]
        points["v55"].append([(x+x1)/2,(y+y1)/2])
    for arm,model in engine.models.items():
        _,score,_=model(first,middle,valid,prior)
        strongest=score.masked_fill(~valid,-1e9).flatten(1).argmax(1).tolist()
        for im,index in zip(images,strongest,strict=True):
            left,top,w,h=frame_transform(*im.size)
            gy,gx=divmod(index,GRID)
            points[arm].append([((gx+.5)*SIZE/GRID-left)/w,((gy+.5)*SIZE/GRID-top)/h])
    return points


def masking(engine):
    frozen=read(EXTERNAL/"frozen.json")
    assert digest(EXTERNAL/"labels.json")==frozen["files"]["labels.json"]
    pred=read(HERE/"predictions.json")
    assert digest(HERE/"predictions.json")==read(HERE/"evaluation.json")["pred_hash"]
    labels={r["id"]:r for r in read(EXTERNAL/"labels.json")}
    saved={r["id"]:r for r in pred["rows"]}
    records=read(EXTERNAL/"inputs.json")
    rows=[]
    for i in range(0,len(records),6):
        batch=records[i:i+6]
        eligible=[j for j,r in enumerate(batch) if r["id"] not in pred["excluded"] and small(labels[r["id"]])]
        if not eligible:
            continue
        images=[read_image(EXTERNAL/r["image"]) for r in batch]
        altered,control=list(images),list(images)
        for j in eligible:
            a,b=rectangles(images[j],labels[batch[j]["id"]]["bbox"])
            altered[j]=remove_patch(images[j],a)
            control[j]=remove_patch(images[j],b)
        variants={k:engine.predict(v) for k,v in (("original",images),("target",altered),("nearby",control))}
        positions=evidence_positions(engine,images)
        for j in eligible:
            ident=batch[j]["id"]
            arms={}
            for arm in ARMS:
                p=variants["original"][arm][j]
                assert torch.allclose(p.cpu(),torch.tensor(saved[ident]["arms"][arm]["p"]),atol=.0001)
                arms[arm]={k:outcomes(v[arm][j]) for k,v in variants.items()}
            x,y,x1,y1=labels[ident]["bbox"]
            hits={a:x<=v[j][0]<=x1 and y<=v[j][1]<=y1 for a,v in positions.items()}
            rows.append(dict(id=ident,arms=arms,strongest_center_inside=hits))
    target=change(rows,("original","target"))
    nearby=change(rows,("original","nearby"))
    specificity={}
    for arm in ARMS:
        deltas=[r["arms"][arm]["nearby"]["p"]-r["arms"][arm]["target"]["p"] for r in rows]
        specificity[arm]=dict(target_drops_more=sum(v>.0001 for v in deltas),
            mean_target_drop_beyond_nearby=mean(deltas) if deltas else None)
    return dict(rows=rows,target=target,nearby=nearby,specificity=specificity,
                strongest_center_hits={a:sum(r["strongest_center_inside"][a] for r in rows) for a in ARMS})


def real_removal(engine,meta=None):
    if meta is None:
        meta=read(R/"category_v56_pairs/manifest.json")["rows"]
    held=[r for r in meta if r["split"]=="holdout"]
    assert {r["group"] for r in held}.isdisjoint(r["group"] for r in meta if r["split"]!="holdout")
    rows=[]
    for r in held:
        pos,neg=[read_image(R/r[k]) for k in ("positive","negative")]
        full=engine.predict([pos,neg])
        local=engine.predict([previous.crop(pos,r["bbox"],.25),previous.crop(neg,r["negative_bbox"],.25)])
        ptarget,pbg=rectangles(pos,r["bbox"])
        ntarget,_=rectangles(neg,r["negative_bbox"])
        def copy_region(dest,src):
            x,y,w,h=dest
            u,v,s,t=src
            edited=pos.copy()
            edited.paste(neg.crop((u,v,u+s,v+t)).resize((w,h)),(x,y))
            return edited
        dx=pbg[0]-ptarget[0]
        dy=pbg[1]-ptarget[1]
        nx=max(0,min(neg.width-ntarget[2],ntarget[0]+round(dx*neg.width/pos.width)))
        ny=max(0,min(neg.height-ntarget[3],ntarget[1]+round(dy*neg.height/pos.height)))
        replaced=engine.predict([copy_region(ptarget,ntarget),copy_region(pbg,(nx,ny,ntarget[2],ntarget[3]))])
        arms={a:dict(present=outcomes(full[a][0]),cleared=outcomes(full[a][1]),
                     present_crop=outcomes(local[a][0]),cleared_crop=outcomes(local[a][1]),
                     replaced_target=outcomes(replaced[a][0]),replaced_nearby=outcomes(replaced[a][1])) for a in ARMS}
        rows.append(dict(id=r["id"],scope=r["scope"],group=r["group"],arms=arms))
    return dict(rows=rows,whole=change([r for r in rows if r["scope"]=="whole"],("present","cleared")),
                replaced_target=change(rows,("present","replaced_target")),replaced_nearby=change(rows,("present","replaced_nearby")),
                known_region_all=change(rows,("present_crop","cleared_crop")),
                known_region_only=change([r for r in rows if r["scope"]=="region_only"],("present_crop","cleared_crop")))


if __name__=="__main__":
    verify_lock()
    engine=Inference()
    report=dict(model_lock=digest(HERE/"frozen.json"),prediction_sha=digest(HERE/"predictions.json"),
                masking=masking(engine),real=real_removal(engine))
    write_json(HERE/"interventions.json",report)
    for k in ARMS:
        print(k,"target mask",report["masking"]["target"][k],"physical",report["real"]["whole"][k])
