"""State13 actual-data ablation; preserve all v1/v2 assets and fixed old evaluation rows."""
from pathlib import Path
import hashlib,importlib.util,json,random,sys,time
from collections import Counter
import torch
from PIL import Image
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/"assembly_errors"
V2=ROOT.parent/"assembly_errors_v2"


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


def dump(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    started=time.monotonic();torch.set_num_threads(2);torch.manual_seed(20261129)
    helpers=module(V2/"train.py","assembly_v3_helpers");m=module(ROOT/"predict.py","assembly_v3_predict")
    protocol=json.loads((ROOT/"protocol.json").read_text(encoding="utf-8"));out=ROOT/"results";out.mkdir(exist_ok=True)
    if (out/"comparison.json").exists():raise ValueError("Existing frozen v3 comparison; do not rerun test")
    acq=json.loads((ROOT/"acquisition.json").read_text(encoding="utf-8"))
    if not acq.get("matching_eligible"):raise ValueError("Actual same-participant/state normal matching insufficient")
    original=json.loads((OLD/"prepared/records.json").read_text());original_count=len(original)
    rows=[dict(r,source_area="assembly_errors") for r in original]
    excluded=json.loads((OLD/"prepared/excluded-unsupported-state-records.json").read_text())
    people=set(protocol["training_participants_for_additions"])
    errors=[dict(r,label=1,split="train",source_area="assembly_errors",auxiliary_state=True) for r in excluded if r["participant"] in people and r["expected_state_id"]==13 and r["source_error_category"]==4]
    if len(errors)!=108:raise ValueError("Unexpected predeclared auxiliary error count")
    normals=[dict(r,source_area="assembly_errors_v3",source_error_category=0,auxiliary_state=True) for r in acq["records"]]
    rows+=errors+normals
    assignments=json.loads((OLD/"prepared/report.json").read_text())["participants"]
    phase={p:s for s,ps in assignments.items() for p in ps};pixel={}
    def image_path(r):return ROOT.parent/r["source_area"]/r["path"]
    for r in rows:
        if phase[r["participant"]]!=r["split"]:raise ValueError("Participant split changed")
        if sha(image_path(r))!=r["sha256"]:raise ValueError("Source photo changed")
        previous=pixel.setdefault(r["pixel_sha256"],r["split"])
        if previous!=r["split"]:raise ValueError("Exact pixel leakage across participant splits")
    dump(ROOT/"records.json",rows)
    dump(out/"provenance.json",{"protocol_sha256":sha(ROOT/"protocol.json"),"v1_records_sha256":sha(OLD/"prepared/records.json"),
        "v1_checkpoint_sha256":sha(OLD/"results/assembly-error-mobilenetv3.pt"),"v2_checkpoint_sha256":sha(V2/"results/assembly-error-v2.pt"),
        "additional_errors":len(errors),"additional_normals":len(normals),"network_bytes":acq["network_bytes"],
        "additional_normal_participants":dict(Counter(r["participant"] for r in normals)),"additional_error_participants":dict(Counter(r["participant"] for r in errors)),
        "old_evaluation_rows_unchanged":True,"evaluation_status":protocol["evaluation_status"],"training_script_sha256":sha(Path(__file__))})
    state=torch.tensor([r["expected_state_id"] for r in rows]);y=torch.tensor([r["label"] for r in rows])
    ids={s:torch.tensor([i for i,r in enumerate(rows) if r["split"]==s]) for s in ("train","val","test")}
    oldtrain=torch.tensor([i for i,r in enumerate(rows[:original_count]) if r["split"]=="train"])
    dev=torch.cat([ids["train"],ids["val"]])
    network=m.encoder().eval();v1state=torch.load(OLD/"results/assembly-error-mobilenetv3.pt",weights_only=True,map_location="cpu")
    network.load_state_dict(v1state["encoder"])
    for p in network.parameters():p.requires_grad=False
    def extract(indexes,boxes=None):
        features=[]
        with torch.inference_mode():
            for start in range(0,len(indexes),24):
                batch=[]
                for i in indexes[start:start+24].tolist():
                    with Image.open(image_path(rows[i])) as image:
                        if boxes is not None:image=m.crop_image(image,boxes[i])
                        batch.append(m.transform(image))
                features.append(network(torch.stack(batch)))
        return torch.cat(features).clone()
    full=torch.zeros(len(rows),576);full[dev]=extract(dev)
    targets=[]
    for r in rows:
        with Image.open(image_path(r)) as im:w,h=im.size
        x,b_y,bw,bh=r["bbox"] if "bbox" in r else r["annotation"]["bbox"]
        targets.append([(x+bw/2)/w,(b_y+bh/2)/h,bw/w,bh/h])
    targets=torch.tensor(targets)
    packs={}
    for data,trainix in [("original",oldtrain),("expanded",ids["train"])]:
        weights=helpers.balanced_weights([rows[i] for i in trainix])
        box=helpers.fit_linear(full[trainix],targets[trainix],weights,1000.)
        predicted={i:m.box_coordinates(p) for i,p in zip(dev.tolist(),m.linear_predict(full[dev],box))}
        crop=torch.zeros(len(rows),576);crop[dev]=extract(dev,predicted)
        packs[data]={"trainix":trainix,"weights":weights,"box":box,"crop":crop,"predicted":predicted}
        print("actual data crop features",data,len(dev),flush=True)
    candidates=[];models={}
    for spec in protocol["candidates"]:
        pack=packs[spec["data"]];tr=pack["trainix"];values=torch.cat([pack["crop"],m.state_features(state)],1)
        linear=helpers.fit_linear(values[tr],2*y[tr]-1,pack["weights"],spec["alpha"])
        raw=m.linear_predict(values[ids["val"]],linear).flatten();vm,_=helpers.metrics(y[ids["val"]].tolist(),torch.sigmoid(2*raw).tolist())
        selected_ok=vm["normal_recall"]>=.5 and vm["error_recall"]>=.5
        candidates.append({"id":spec["id"],"data":spec["data"],"alpha":spec["alpha"],"val":vm,"eligible":selected_ok,"train_count":len(tr)})
        models[spec["id"]]={"classifier":linear,"pack":pack,"spec":spec}
        print("candidate",spec["id"],"val F1",vm["macro_f1"],"normal recall",vm["normal_recall"],"error recall",vm["error_recall"],flush=True)
    winner=max(range(len(candidates)),key=lambda i:(candidates[i]["eligible"],candidates[i]["val"]["macro_f1"],candidates[i]["val"]["balanced_accuracy"],-i))
    chosen=candidates[winner]["id"]
    dump(out/"selection-before-test.json",{"selected_candidate":chosen,"candidates":candidates,"test_used_for_selection":False,"protocol_sha256":sha(ROOT/"protocol.json")})
    # Winner now fixed. Both predeclared same-method ablation arms are evaluated once.
    full[ids["test"]]=extract(ids["test"])
    for pack in packs.values():
        pack["predicted"].update({i:m.box_coordinates(p) for i,p in zip(ids["test"].tolist(),m.linear_predict(full[ids["test"]],pack["box"]))})
        pack["crop"][ids["test"]]=extract(ids["test"],pack["predicted"])
    required={chosen,"crop_original_alpha100","crop_expanded_alpha100"}
    ablation={};all_prob={};calibration={}
    for name in required:
        model=models[name];values=torch.cat([model["pack"]["crop"],m.state_features(state)],1)
        raw=m.linear_predict(values,model["classifier"]).flatten()
        temperature,nt,et=helpers.calibrate(y[ids["val"]],raw[ids["val"]]);prob=torch.sigmoid(2*raw/temperature)
        calibration[name]=(temperature,nt,et);all_prob[name]=prob
        ablation[name]={("expanded_training_pool" if s=="train" else s):helpers.metrics(y[indexes].tolist(),prob[indexes].tolist(),nt,et)[0] for s,indexes in ids.items()}
    v1={r["path"]:r for r in json.loads((OLD/"results/predictions.json").read_text())}
    v2={r["path"]:r for r in json.loads((V2/"results/predictions.json").read_text(encoding="utf-8"))}
    v1report=json.loads((OLD/"results/metrics.json").read_text());v2report=json.loads((V2/"results/comparison.json").read_text(encoding="utf-8"))
    oldthresholds=(v1report["normal_threshold"],v1report["error_threshold"]);v2thresholds=(v2report["normal_threshold"],v2report["error_threshold"])
    temp,nt,et=calibration[chosen];prob=all_prob[chosen]
    comparison={"selected_candidate":chosen,"evaluation_status":protocol["evaluation_status"],"ablation":ablation,
        "ablation_training_scope":"expanded_training_pool evaluates common658 training-pool photos; original candidate fitted only457. metrics.train separately compares all models on original457.",
        "metrics":{},"per_error_subtype":{},"participant_intervals":{},"temperature":temp,"normal_threshold":nt,"error_threshold":et,
        "approval_eligible":False,"expanded_train_count":len(ids["train"]),"original_train_count":len(oldtrain)}
    predictions=[]
    for split in ["train","val","test"]:
        indexes=torch.tensor([i for i in ids[split].tolist() if i<original_count]);batch=[rows[i] for i in indexes]
        p1=[v1[r["path"]]["scores"][1] for r in batch];p2=[v2[r["path"]]["v2_error_score"] for r in batch];p3=prob[indexes].tolist();labels=y[indexes].tolist()
        comparison["metrics"][split]={"v1":helpers.metrics(labels,p1,*oldthresholds)[0],"v2":helpers.metrics(labels,p2,*v2thresholds)[0],"v3":helpers.metrics(labels,p3,nt,et)[0]}
        comparison["per_error_subtype"][split]={}
        for subtype in sorted({r["source_error_category"] for r in batch}):
            take=[j for j,r in enumerate(batch) if r["source_error_category"]==subtype]
            comparison["per_error_subtype"][split][str(subtype)]={name:helpers.metrics([labels[j] for j in take],[ps[j] for j in take],*thresholds)[0] for name,ps,thresholds in [("v1",p1,oldthresholds),("v2",p2,v2thresholds),("v3",p3,(nt,et))]}
        if split!="train":comparison["participant_intervals"][split]={"v1":helpers.cluster_intervals(batch,p1,oldthresholds),"v3":helpers.cluster_intervals(batch,p3,(nt,et))}
        _,decisions=helpers.metrics(labels,p3,nt,et)
        predictions += [{**r,"v1_error_score":p1[j],"v2_error_score":p2[j],"v3_error_score":p3[j],"v3_decision":decisions[j]} for j,r in enumerate(batch)]
    selected=models[chosen];checkpoint=out/"assembly-error-v3.pt"
    torch.save({"encoder":network.state_dict(),"classifier":selected["classifier"],"box_regressor":selected["pack"]["box"],
        "candidate_id":"predicted_crop224","selected_candidate":chosen,"temperature":temp,"normal_threshold":nt,"error_threshold":et,
        "approval_eligible":False,"release_status":"research_only_not_for_approval"},checkpoint)
    comparison["elapsed_seconds"]=time.monotonic()-started
    dump(out/"comparison.json",comparison);dump(out/"predictions.json",predictions)
    dump(out/"manifest.json",{"id":"industreal-errors-v3","title":"IndustReal 실제 부품 오류 보강 비교 v3","domain":"industreal_stemfie_car",
        "model_version":"state13-real-data-transfer-v3","data_version":f"industreal-original639-aux{len(errors)+len(normals)}-train-only",
        "license":"Dataset Apache-2.0; torchvision BSD-3-Clause code and ImageNet pretrained-weight terms apply",
        "checkpoint":checkpoint.name,"checkpoint_sha256":sha(checkpoint),"expected_state_ids":["8","18"],"context_label":"기대 조립 상태",
        "approval_eligible":False,"selected_candidate":chosen,"limitations":["반복 개발에 사용한 검증103장과 기존 시험79장의 탐색 비교입니다. 새로운 독립 평가가 아닙니다.",
        "상태13의 실제 부품 오류와 같은 훈련 참가자의 정상 사진을 보조 학습에 추가했습니다. API는 상태8·18만 지원합니다.",
        "IndustReal 자동차 연구이며 실제 레고·종이접기 검사·오류 위치·수정 안내·조립 승인을 제공하지 않습니다.",
        "소수 참가자 자료로 보류율이나 오승인율의 실사용 안전성을 증명하지 못합니다."]})
    print(json.dumps({"winner":chosen,"metrics":comparison["metrics"],"ablation":ablation,"elapsed":comparison["elapsed_seconds"]},ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":main()
