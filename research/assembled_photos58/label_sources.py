"""Publish manual, partial instance annotations; all boxes were drawn before model inference."""
from pathlib import Path
from urllib.parse import quote
import json
import hashlib
from PIL import Image, ImageDraw

HERE=Path(__file__).resolve().parent
O=json.loads((HERE/'origins.json').read_text('utf-8'))
PD='Public domain, released by the photographer'
SOURCES={
 'variety':('train','priwo-2005','Priwo',PD,'https://creativecommons.org/publicdomain/mark/1.0/'),
 'base':('train','priwo-2005','Priwo (color adjustment by Hohum)',PD,'https://creativecommons.org/publicdomain/mark/1.0/'),
 'macro':('train','colored-row','Kenny Louie','CC BY 2.0','https://creativecommons.org/licenses/by/2.0/'),
 'mixed':('dev','two-duplo','Klasbricks (color adjustment by Hohum)',PD,'https://creativecommons.org/publicdomain/mark/1.0/'),
 'stack2':('test','six-red','Leif Jørgensen','CC BY-SA 4.0','https://creativecommons.org/licenses/by-sa/4.0/'),
}
# All coordinates in the distributed upright pixel frame, order L T R B.
REGIONS={
 'variety':[
 ('3001',(196,12,340,92),'on_wall','red, top row 2×4 with front edge and seam on both ends'),
 ('3001',(333,9,474,88),'on_wall','red, next top-row standard brick'),
 ('3001',(45,62,150,210),'on_wall','red, top of left wall along receding axis, four rows'),
 ('3001',(25,184,116,333),'on_wall','red, full top and front of left-wall brick'),
 ('3001',(146,127,291,204),'near_wall','light gray inverted, three large tubes and full-height side'),
 ('3001',(409,139,544,216),'near_wall','white on its side, three large tubes and four stud edges'),
 ('3003',(667,99,734,178),'on_wall','red rightmost 2×2 full height; complete square top and front edge'),
 ('3003',(537,53,610,137),'on_wall','red step 2×2 full height near upper right'),
 ],
 'base':[
 ('3001',(113,387,276,530),'attached_to_duplo','red 2×4 across yellow DUPLO, height visible at right'),
 ('3001',(396,558,548,705),'loose','isolated red two-by-four LEGO System brick'),
 ('3001',(333,418,486,550),'loose','blue inverted, full-depth side and three tubes'),
 ('3001',(404,262,551,368),'loose','blue inverted, full-depth side and three tubes'),
 ('3001',(547,330,689,469),'loose','gray inverted, full-depth side and three tubes'),
 ],
 'macro':[
 ('3001',(32,240,398,699),'touching','blue, eight studs and full-height front'),
 ('3001',(391,239,754,699),'touching','red, eight studs and full-height front'),
 ('3001',(743,236,1104,695),'touching','orange, eight studs and full-height front'),
 ('3001',(1064,235,1458,696),'touching','yellow, eight studs and full-height front'),
 ],
 'mixed':[
 ('3001',(319,596,669,886),'loose_near_duplo','solid studs and smaller scale; four rows of two; full height'),
 ],
 'stack2':[
 ('3001',(528,50,582,74),'on_sculpture','top bar, red, standard four-stud length, source identifies six eight-stud bricks'),
 ('3001',(491,64,543,89),'on_sculpture','left cantilever; right end passes below top bar'),
 ('3001',(567,66,622,92),'on_sculpture','right cantilever; left end passes below top bar'),
 ('3001',(528,82,581,106),'on_sculpture','central cross bar just above the feet'),
 ('3001',(512,94,548,123),'on_sculpture','left foot viewed end-on, mounted perpendicular to crossbar'),
 ('3001',(563,94,598,126),'on_sculpture','right foot viewed end-on, mounted perpendicular to crossbar'),
 ],
}

def record(k):
    o=O[k];r=dict(o);split,group,artist,lic,lu=SOURCES[k];w,h=r['size']
    r.update(split=split,group=group,source='https://commons.wikimedia.org/wiki/File:'+quote(o['title'].replace(' ','_')),artist=artist,license=lic,license_url=lu)
    r['regions']=[dict(design_id=design,bbox_xyxy=list(box),bbox_xyxy_norm=[round(x/y,8) for x,y in zip(box,(w,h,w,h))],context=context,evidence=evidence) for design,box,context,evidence in REGIONS[k]]
    return r

if __name__=='__main__':
 for split,keys in [('train-dev',[k for k in REGIONS if SOURCES[k][0]!='test' and k!='macro']),('test',[k for k in REGIONS if SOURCES[k][0]=='test'])]:
    if not keys:continue
    items=[record(k) for k in keys]
    if split=='train-dev' and (HERE/'paco-train.json').exists():
        for row in json.loads((HERE/'paco-train.json').read_text('utf-8'))['photos']:
            if row['key']=='paco-3020-00':
                continue  # Source's 3020 folder contains this tall four-stud part. Reject after visual review.
            if row['key']=='paco-3020-12':
                w,h=row['size'];b=[35,28,152,207]
                row['regions']=[dict(design_id='3020',bbox_xyxy=b,bbox_xyxy_norm=[round(x/y,8) for x,y in zip(b,(w,h,w,h))],context='attached_plate',evidence='Two rows of four solid studs on upper dark plate. Front single plate layer is raised one plate above the aligned light gray plate. Box traces only the upper part.')]
            items.append(row)
    p=HERE/(split+'.json');p.write_text(json.dumps(dict(schema=1,partial_annotations=True,photos=items),indent=2,ensure_ascii=False),encoding='utf-8');print(split,len(items),sum(len(s['regions']) for s in items),hashlib.sha256(p.read_bytes()).hexdigest())
