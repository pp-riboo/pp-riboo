"""Show the two actual, successive photographs and the frozen verifier outputs."""
from PIL import Image, ImageDraw, ImageFont, ImageOps
from collect_reference import HERE,RESEARCH,crop,read


def main():
    root=RESEARCH.parent
    fontpath=root/"unity/Assets/Yaneodo/Resources/Fonts/NotoSansCJKkr-Regular.otf"
    def font(size):
        return ImageFont.truetype(str(fontpath),size)
    data=RESEARCH/"manual_real_v57"
    case=read(data/"slot-cases.json")["cases"][0]
    frames={f["role"]:f for f in case["frames"]}
    results={r["role"]:r for r in read(HERE/"microscope.json")["rows"]}
    sheet=Image.new("RGB",(920,560),"#faf9f5")
    pen=ImageDraw.Draw(sheet)
    pen.text((26,13),"레고 현미경 · 접안부 13단계",fill="#182732",font=font(28))
    pen.text((26,59),"설명서 66쪽의 부품 4742가 지정한 자리에 있는지 비교했습니다.",fill="#344857",font=font(18))
    for i,(key,label) in enumerate((("query_absent","장착하기 전"),("query_present","장착한 뒤"))):
        src=frames[key]
        pred=results[key]
        tone="#a0472b" if pred["predicts_missing"] else "#236458"
        x=26+446*i
        pen.text((x,103),label,fill="#182732",font=font(21))
        with Image.open(data/src["path"]) as raw:
            im=raw.convert("RGB")
        scene=im.resize((312,312),Image.Resampling.BICUBIC)
        a,b,c,d=src["bbox_xyxy"]
        ImageDraw.Draw(scene).rectangle((int(a*312),int(b*312),int(c*312),int(d*312)),outline="#fcbb40",width=3)
        sheet.paste(scene,(x,143))
        zoom=crop(im,src["bbox_xyxy"])
        zoom=ImageOps.contain(zoom,(100,100),Image.Resampling.NEAREST)
        sheet.paste(zoom,(x+320,149))
        pen.text((x+320,260),"지정 위치",fill="#445360",font=font(15))
        decision="비어 있음" if pred["predicts_missing"] else "부품 있음"
        pen.text((x,467),"모델 판정  "+decision,fill=tone,font=font(22))
    pen.text((26,520),"실제 연속 촬영 · 위치는 사람이 지정  |  LegoMicroscope (Betz et al.) · CC BY-SA 4.0",font=font(15),fill="#445360")
    sheet.save(HERE/"physical-slot-example.jpg",quality=91)


if __name__=="__main__":
    main()
