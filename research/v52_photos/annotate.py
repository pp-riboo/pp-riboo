"""Human-reviewed boxes on original physical scenes. Coordinates are percentages of the oriented frame."""
import hashlib
import json
from pathlib import Path
from PIL import Image

HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

# Include only readily identifiable full flight vehicles as CAD targets.
# Other boxes identify a visibly different physical assembly, without asserting a set ID.
BOXES={
 "33963475":("holt","train",{"928":(57.4,36.8,89.1,62),"station":(30.8,15.8,50.3,42.8),"long-wing":(2.2,49,28,87.5),"jet":(39,59.7,56.5,75)}),
 "33554926":("holt","train",{"station":(52.8,12.5,89,40),"long-wing":(2,47.2,40.5,84.3),"jet":(67,58.5,99.2,74.2),"sat-rover":(39,58.8,56.4,79)}),
 "62512152":("space-display","train",{"928":(14.4,44.8,37.8,95),"918":(54.2,53.5,70.1,87.2),"white-ship":(48.2,38,61.5,75),"cabin":(76.8,44.8,89.3,81)}),
 "62512150":("space-display","train",{"918":(8.0,42.2,50.2,88.4),"cabin":(66.2,43.6,91.1,81),"dish-tower":(43,1,60.3,87)}),
 "62512156":("space-display","train",{"928":(20.6,43.5,49.3,90.6),"924":(10.7,39.9,28.7,68.7),"918":(61.4,52.1,77.2,91.1),"launch-tower":(47.0,10.5,57.4,73)}),
 "62512158":("space-display","train",{"928":(9.9,26.1,28.6,50),"918":(24.5,35,36.6,54.8),"large-cruiser":(60.2,39.7,91.7,89.7)}),
 "62512162":("space-display","train",{"924":(37.6,41.1,60.4,59.2),"platform":(0,41.2,33.3,82.2),"launch-tower":(87,19.5,97.4,61.8)}),
 "62512161":("space-display","train",{"918":(28.9,27.5,61.1,79.9),"dish-tower":(71.7,2.5,95.5,76.0)}),
 "10220876":("red-surface","train",{"918":(13.2,4.5,66.6,59.2),"radar-car":(60.2,38.2,89.7,71.8),"saucer":(25.5,53.7,60.9,95.8)}),
 "32849150":("bricking-bavaria","train",{"924":(28.4,22.9,67.6,69.5),"dish-station":(85.2,7.2,99.9,53.0)}),
 "32750318":("home-collection","dev",{"928":(53.7,3.1,89.5,97.1),"dish-station":(19.1,7.8,37,66.8),"moon-buggy":(40.4,38.8,47.3,57.2)}),
 "33130400":("home-collection","dev",{"928":(43.1,72.7,72.6,93.5),"white-spacecraft":(64.6,74.2,93.6,99.2),"rover":(73,45,92.4,63.1)}),
 "18783817":("separate-display","dev",{"928":(41.8,34.5,73.8,61.4),"918":(10,37.4,27.2,59.9),"white-ship":(29.8,17.2,43.8,57),"jet":(50,68.2,70.1,92.3)}),
}

def main():
    if (HERE/"records-boxes.json").exists(): raise SystemExit("Reviewed records already exist")
    catalog={r["id"]:r for r in json.loads((HERE/"catalog.json").read_text())}
    rows=[];attribution=[]
    for cam,(group,role,objects) in BOXES.items():
        out=HERE/"images"/(cam+".png");out.parent.mkdir(exist_ok=True)
        review=HERE/"review"/out.name
        if not out.exists():out.write_bytes(review.read_bytes())
        with Image.open(out) as im:
            assert not im.getexif() and not im.info
            w,h=im.size
        targets=[]
        for id,coords in objects.items():
            box=[round(c*n/100) for c,n in zip(coords,(w,h,w,h))]
            assert 0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h
            known=id.isdigit()
            targets.append(dict(id=id if known else group+"-"+id,box=box,
                reference=None,templates=[],known_cad=known,role="query" if known else "distractor"))
        rows.append(dict(id=cam,image=out.relative_to(HERE.parent).as_posix(),sha256=sha(out),
            width=w,height=h,group=group,split=role,targets=targets,exhaustive=False))
        c=catalog[cam];attribution.append(dict(id=cam,title=c["title"],source=c["page"],creator=c["credit"].split(" from ")[0],
            original_sha1=c["sha1"],license=c["license"],license_url=c["license_url"],changes="Oriented if needed, resized, stripped metadata, manually annotated visible boxes."))
    locked={r["group"]:r["split"] for r in rows}
    assert all(locked[r["group"]]==r["split"] for r in rows)
    (HERE/"records-boxes.json").write_text(json.dumps(rows,indent=2))
    (HERE/"attribution.json").write_text(json.dumps(attribution,indent=2))
    print("images",len(rows),"known",sum(t["known_cad"] for r in rows for t in r["targets"]))
if __name__=="__main__":main()
