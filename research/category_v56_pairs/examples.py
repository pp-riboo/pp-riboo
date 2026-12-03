"""Training-only visual examples of two complete removals and one local relocation."""
from PIL import Image,ImageDraw,ImageOps
from verify import HERE,R,read

def main():
    source={r["reviewed_record"]:r for r in read(HERE/"attribution.json")}
    lookup={r["id"]:r for r in read(HERE/"manifest.json")["rows"]}
    records=[lookup[source[k]["id"]] for k in ("s007c0e007","s022c0e019","s011c0e013")]
    result=Image.new("RGB",(900,3*222+35),"white");draw=ImageDraw.Draw(result)
    draw.text((12,6),"Before pick",fill="black");draw.text((325,6),"After placement",fill="black")
    draw.text((635,6),"Same location, enlarged",fill="black")
    for j,record in enumerate(records):
        assert record["split"]=="train"
        y=25+222*j;draw.text((12,y),record["id"]+"    "+record["scope"],fill="black")
        for k,key in enumerate(("positive","negative")):
            with Image.open(R/record[key]) as im:original=im.convert("RGB")
            x0,y0,x1,y1=[round(v*dim) for v,dim in zip(record["bbox"],[original.width,original.height]*2)]
            roi=original.crop((max(0,x0-10),max(0,y0-10),min(original.width,x1+10),min(original.height,y1+10)))
            roi=ImageOps.contain(roi,(120,176),Image.Resampling.NEAREST)
            result.paste(roi,(637+k*130,y+52+(145-roi.height)//2))
            marked=original.copy();ImageDraw.Draw(marked).rectangle((x0,y0,x1,y1),outline="#00ee66",width=3)
            marked.thumbnail((302,190),Image.Resampling.LANCZOS);result.paste(marked,(12+k*313,y+18))
    result.save(HERE/"training-examples.jpg",quality=93)
if __name__=="__main__":main()
