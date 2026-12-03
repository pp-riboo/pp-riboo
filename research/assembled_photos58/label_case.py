"""Prediction-blind second external photo. Named designs follow visible plate outlines and stud counts."""
from pathlib import Path
import hashlib
import json
from PIL import Image, ImageDraw

HERE=Path(__file__).resolve().parent
src=json.loads((HERE/'edinburgh-source.json').read_text('utf-8'))
path=HERE/src['path'];w,h=src['size'];assert hashlib.sha256(path.read_bytes()).hexdigest()==src['sha256']
truth=[('3020',(489,417,882,717),[(493,575),(747,419),(880,503),(627,682)],'At the front-most corner the upper-layer seams form a 2×4 plate. Eight studs, four on each diagonal row; the entire front side is one plate thick.'),('3958',(220,67,851,417),[(222,192),(547,73),(851,208),(505,386)],'White square lid accent. Six studs on each outer edge, uninterrupted white one-layer side edges. Center obscured by logo parts.')]
photo=dict(src,split='test',group='edinburgh-pi-case',artist='Interactive Content Service, The University of Edinburgh',license='CC BY-SA 4.0',license_url='https://creativecommons.org/licenses/by-sa/4.0/',source=src['source_pdf'],regions=[])
preview=Image.open(path);draw=ImageDraw.Draw(preview)
for part,b,top,evidence in truth:
    photo['regions'].append(dict(design_id=part,bbox_xyxy=b,bbox_xyxy_norm=[round(x/y,8) for x,y in zip(b,(w,h,w,h))],manual_page=1,manual_step_name='Finally make a lid for your base.',top_face_polygon_px=top,context='attached_plate',evidence=evidence))
    col='#0064c8' if part=='3020' else '#6b297e';draw.line(top+top[:1],fill=col,width=5);draw.text((b[0]+5,b[3]-18),part,fill=col,stroke_width=2,stroke_fill='white')
preview.thumbnail((700,700));preview.save(HERE/'case-annotations.jpg')
doc=dict(schema=1,partial_annotations=True,photos=[photo],scope='Second external source only. Author shows the same decorative lid while instructing to make the lid in the last of five unnumbered panels on page 1. The paper does not itemize these design IDs. Labels derived from the physical original, not the model or the instruction diagrams. 3958 is an out-of-catalog control, not a 17-class accuracy target.')
(HERE/'test-case.json').write_text(json.dumps(doc,indent=2,ensure_ascii=False),encoding='utf-8')
