"""Contact sheet of preselected real test photos with predictions and their known labels."""
from PIL import Image,ImageDraw,ImageOps,ImageFont
from acquire import HERE,R,read
import hashlib

rows=read(HERE/"predictions.json")
wanted=("3023","2445","3022","3001","3003","3024")
keep=[]
for p in wanted:
    pool=[r for r in rows if r["part_id"]==p]
    pool.sort(key=lambda r:hashlib.sha256(("v57-examples/"+r["source_member"]).encode()).hexdigest())
    keep+=pool[:1]
sheet=Image.new("RGB",(660,432),"#f2f4f5")
draw=ImageDraw.Draw(sheet)
font=ImageFont.load_default(size=15)
for i,r in enumerate(keep):
    x=(i%3)*220
    y=(i//3)*216
    with Image.open(R/r["root"]/r["path"]) as im:
        im=ImageOps.contain(im.convert("RGB"),(202,153))
    sheet.paste(im,(x+(220-im.width)//2,y+5+(153-im.height)//2))
    draw.text((x+10,y+161),"Actual design "+r["part_id"],font=font,fill="#222f39")
    draw.text((x+10,y+185),"v57: "+str(r["v57"]["observed_design"] or "no ID"),font=font,fill="#244f6a")
sheet.save(HERE/"real-photos.jpg",quality=88)
