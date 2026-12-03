"""Inspect additional source metadata after checking official public dataset cards."""
import json
import concurrent.futures as cf
from acquire import STAGE,BASE,EXCLUDE,get,read,save,info,fetch,sheets

def main():
    existing=read(STAGE/"sources.json")
    used={r["name"].split("/")[0] for r in existing}
    names=["LeRobot-worldwide-hackathon/320-Quarter_Brain-lego_picking","weiye11/0605_pi0_100"]
    hits=json.loads(get(BASE+"/api/datasets?search=lego&limit=1000",8000000))
    for row in hits:
        n=row["id"]
        if "/" not in n or n.split("/")[0] in used|EXCLUDE:continue
        if not any(t in n.lower() for t in ["so-","so_","so100","so101","pick","bin","basket","box","place","duplo","cube","robot","stack","grasp","grab","move","remove"]):continue
        names.append(n)
    def one(n):
        try:return info(n)
        except Exception:return None
    with cf.ThreadPoolExecutor(max_workers=10) as ex:candidates=list(ex.map(one,names[:180]))
    index=[]
    for row in candidates:
        if row is None or any(row["name"]==r["name"] for r in existing):continue
        key=row["name"].split("/")[0]
        if key in used and key!="LeRobot-worldwide-hackathon":continue
        index.append(len(existing));existing.append(row);used.add(key)
    save(STAGE/"sources.json",existing)
    print("extra",[(i,existing[i]["name"]) for i in index],flush=True)
    jobs=[(i,k,0) for i in index for k in range(min(2,len(existing[i]["cameras"])))]
    sheets(fetch(jobs),"extras")

if __name__=="__main__":main()
