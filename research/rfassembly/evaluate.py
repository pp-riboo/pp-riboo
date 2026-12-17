"""Locked cross-product evaluation. Pose is supplied in the synthetic inspection benchmark."""
from train import *
from generate import generate,meshes,raster
from PIL import Image, ImageOps

EVAL=RUN/"evaluation"
SOURCES=("assembled_photos58/test.json","assembled_photos58/test-case.json",
         "assembled_eval57/manifest.json","manual_real_v57/manifest.json")

def verify():
    frozen=read(RUN/"freeze.json"); setup=read(RUN/"setup.json")
    assert frozen["setup_sha"]==sha(RUN/"setup.json")
    assert setup["code_sha"]==sha(A/"train.py") and setup["plan_sha"]==sha(A/"plan.json")
    assert setup["generator_sha"]==sha(A/"generate.py")
    assert sha(RUN/frozen["checkpoint"])==frozen["sha256"]
    return frozen,setup

def reference_evidence(rgb,key,view,net_masks):
    # No query segmentation or error ID from the annotations is read by this function.
    buffer,palette=raster(key,view)
    ids=buffer[:,:,0];areas=np.bincount(ids.ravel())
    visible=np.flatnonzero(areas>=plan["min_probe_pixels"])
    visible=visible[visible!=0]
    if len(visible)==0:return {}
    ideal=palette[ids]*(buffer[:,:,1:2].astype("float32")/206)+buffer[:,:,2:3].astype("float32")*.20
    ideal=np.clip(ideal,0,255)
    difference=np.abs(ideal-rgb.astype("float32")).mean(2)
    iou=masks_iou(net_masks,ids,visible)
    coverage=np.zeros(len(visible),np.float32)
    ix,jx=linear_sum_assignment(-iou)
    coverage[ix]=iou[ix,jx]
    scores={}
    parts=meshes(key)[0]
    for i,idx in enumerate(visible):
        eroded=cv2.erode((ids==idx).astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
        if not eroded.any():eroded=ids==idx
        err=float(np.minimum(1,difference[eroded]/85).mean())
        gap=1-float(coverage[i])
        scores[parts[int(idx)-1][1]]=dict(rgb=err,seg=gap,joint=err*(.5+.5*gap))
    return scores

def summarize(events,method,threshold):
    n0=n1=fp=tp=local=0
    for label,scores in events:
        best=max(scores,key=lambda k:scores[k][method]) if scores else None
        alarm=bool(best is not None and scores[best][method]>=threshold)
        if label:
            n1+=1;tp+=int(alarm);local+=int(alarm and best==label)
        else:n0+=1;fp+=int(alarm)
    return dict(cut=threshold,normal=n0,missing=n1,false_alerts=fp,alerts_on_missing=tp,
                correct_instance_and_alert=local,missed=n1-tp)
def choose(events,method):
    # Fixed grid on validation; prefer localization then fewer false alarms, then higher cut.
    grid=[summarize(events,method,t/100) for t in range(0,102,1)]
    valid=[g for g in grid if g["false_alerts"]<=.1*g["normal"]]
    return max(valid,key=lambda g:(g["correct_instance_and_alert"],-g["false_alerts"],g["cut"]))

def score_split(net,split,cut,chosen=None):
    samples,info=load(split)
    allowed="comet-" if split=="dev" else "truck31146-"
    assert all(s["meta"]["step"].startswith(allowed) for s in samples)
    events=[];keys=[]
    def collect(s,prob,masks):
        m=s["meta"]
        scores=reference_evidence(s["rgb"],m["step"],m["view"],masks)
        label=m["changed"]
        assert not label or label in scores
        events.append((label,scores));keys.append(m["step"])
    metric=validate(net,samples,[cut],collect)[cut]
    results={};detail={}
    for method in ["rgb","seg","joint"]:
        if chosen is None: results[method]=choose(events,method)
        else: results[method]=summarize(events,method,chosen[method]["cut"])
        detail[method]={k:summarize([e for e,key in zip(events,keys) if key==k],method,results[method]["cut"])
                        for k in sorted(set(keys))}
    return dict(manifest=info,mask50=metric,known_pose=results,steps=detail)

def boxes_for_masks(masks):
    boxes=[]
    for m in masks.cpu().numpy():
        x,y,w,h=cv2.boundingRect(m.astype(np.uint8))
        boxes.append([x,y,x+w,y+h])
    return np.array(boxes,dtype=float).reshape(-1,4)

def pair_iou(a,b):
    low=np.maximum(a[:,None,:2],b[None,:,:2])
    high=np.minimum(a[:,None,2:],b[None,:,2:])
    inter=(high-low).clip(min=0).prod(-1)
    union=(a[:,2:]-a[:,:2]).prod(-1)[:,None]+(b[:,2:]-b[:,:2]).prod(-1)[None,:]-inter
    return inter/np.maximum(1,union)

def real_boxes(net,cut):
    # Sparse annotations. Precision is undefined; never score unmarked bricks as negatives.
    seen=set();counts=Counter();groups={}
    for file in SOURCES:
        src=R/file
        group=Counter()
        for p in read(src)["photos"]:
            path=(src.parent/p["path"]).resolve()
            assert path.is_relative_to(src.parent.resolve()) and sha(path)==p["sha256"]
            assert p["sha256"] not in seen
            seen.add(p["sha256"])
            with Image.open(path) as im: arr=np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
            h,w=arr.shape[:2]
            scale=SIZE/max(h,w)
            sw,sh=round(w*scale),round(h*scale)
            x,y=(SIZE-sw)//2,(SIZE-sh)//2
            q=np.full((SIZE,SIZE,3),128,dtype=np.uint8)
            q[y:y+sh,x:x+sw]=cv2.resize(arr,(sw,sh),interpolation=cv2.INTER_AREA)
            pr,masks=next(predictions(net,[q],cut))
            predicted=boxes_for_masks(masks)
            # Only the scoring code below uses marked locations.
            boxes=np.array([s["bbox_xyxy"] for s in p["regions"]],float).reshape(-1,4)
            if file.startswith("manual_real_v57/"):
                assert boxes.max()<=1
                boxes*=[w,h,w,h]
            assert (boxes>=0).all() and (boxes<=[w,h,w,h]).all()
            boxes=boxes*[sw/w,sh/h,sw/w,sh/h]+[x,y,x,y]
            group.update(scenes=1,marked=len(boxes),detected=match(pair_iou(boxes,predicted)),
                         predictions=len(predicted))
        groups[file.split("/")[0]+"/"+src.stem]=dict(group)
        counts.update(group)
    return dict(scope="historical, partial boxes only; no ID or error labels",total=counts,by_source=groups)

def main():
    seed()
    frozen,setup=verify()
    EVAL.mkdir(exist_ok=True)
    assert not (EVAL/"test.json").exists()
    net,_=model(RUN/frozen["checkpoint"]); net.eval()
    cut=frozen["cut"]
    lock=EVAL/"validation.json"
    if not lock.exists():
        val=score_split(net,"dev",cut)
        assert val["manifest"]==setup["development"]
        assert val["mask50"]==frozen["metrics"]
        save(lock,dict(validation=val,model=frozen["sha256"],code=sha(A/"evaluate.py")))
    locked=read(lock)
    assert locked["model"]==frozen["sha256"] and locked["code"]==sha(A/"evaluate.py")
    print("frozen validation",locked["validation"]["known_pose"],flush=True)
    if not (D/"test/coco.json").is_file():generate("test")
    result=score_split(net,"test",cut,locked["validation"]["known_pose"])
    result["validation_sha"]=sha(lock)
    result["real_regions"]=real_boxes(net,cut)
    save(EVAL/"test.json",result)
    print(json.dumps({k:result[k] for k in ("mask50","known_pose","real_regions")}),flush=True)

if __name__=="__main__": main()
