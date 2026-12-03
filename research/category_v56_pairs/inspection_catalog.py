"""Find explicitly licensed real inspection-camera recordings, excluding simulated captures."""
import json
from acquire import BASE,STAGE,get,save

if __name__=="__main__":
    items=json.loads(get(BASE+"/api/datasets?author=akoniti&limit=100",5000000))
    collection=json.loads(get(BASE+"/api/collections/akoniti/so-101-duplo-inspection-data-vla-digital-twin-6af9610802014765d70d3423",2000000))
    names=[r["id"] for r in collection.get("items",[]) if r.get("type")=="dataset"]
    findings=[]
    for name in names[:16]:
        row=json.loads(get(BASE+"/api/datasets/"+name,8000000))
        files=[r["rfilename"] for r in row.get("siblings",[])]
        findings.append({"name":name,"license":(row.get("cardData") or {}).get("license"),"sha":row["sha"], "videos":[v for v in files if v.endswith(".mp4")][:32],"list":[v for v in files if "episode" in v and "meta" in v][:3]})
    save(STAGE/"inspection.json",findings);print([(r["name"],r["license"],r["videos"][:4]) for r in findings])
