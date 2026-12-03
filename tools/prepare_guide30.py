"""Authored six-step lesson mapped visually to official 21340 book 2 pp30-31.
OMR supplies geometry, never AI-generated 3D or an automatic instruction mapping.
"""
from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'unity/Assets/Yaneodo/Resources/Lego/candidate-21340.json'
asset=json.loads(source.read_text(encoding='utf-8'));panel=[p for p in asset['parts'] if p['id'].startswith('root/6/')];comet=[p for p in panel if p['id'].startswith('root/6/177/')]
assert len(comet)==13
texts=[
 ('둥근 받침 준비','검은 원형 받침을 놓아 주세요. 돌기가 있는 면이 위를 향해요.','검은 원형 받침 1개','root/6/177/6','검은 원형 받침을 가운데에 놓아 주세요.'),
 ('연결 부품 세 개','검은 연결 부품 3개를 원형 받침 가장자리에 놓고 눌러 주세요.','검은 연결 부품 3개','root/6/177/8','비어 있는 자리에 검은 연결 부품을 눌러 끼워 주세요.'),
 ('하얀 꼬리 붙이기','흰 원형 부품 2개를 포개고, 긴 꼬리 부품을 옆으로 연결해요.','흰 원형 2개 · 긴 꼬리 1개','root/6/177/14','긴 흰색 꼬리를 받침 옆 연결 부위에 맞춰 주세요.'),
 ('노란 테두리 두르기','꼬리 위에 작은 흰 부품을 더하고, 노란 곡선 4개를 둘러 주세요.','작은 흰 부품 1개 · 노란 곡선 4개','root/6/177/18','빠진 노란 곡선을 둥근 테두리와 이어지도록 끼워 주세요.'),
 ('둥근 덮개 마무리','가운데에 흰 원형 덮개를 얹고 살짝 눌러요. 혜성 장식이 완성돼요.','흰 원형 덮개 1개','root/6/177/22','가운데 흰 원형 덮개를 아래쪽 연결부에 맞춰 눌러 주세요.'),
 ('밤하늘에 연결하기','설명서 34번까지 만든 패널의 파란 연결 핀에 혜성 장식을 꽂아요.','완성한 혜성 · 준비된 패널','ALL','완성한 혜성을 패널 오른쪽의 파란 연결 핀에 꽂아 주세요.')]
def bounds(parts):
    return [(min(p['vertices'][i::3])+max(p['vertices'][i::3]))/2 for i in range(3)] if len(parts)==1 else [(min(min(p['vertices'][i::3]) for p in parts)+max(max(p['vertices'][i::3]) for p in parts))/2 for i in range(3)]
pack=dict(id='lego-21340-comet',title='혜성 장식 만들기',product_number='21340',content_version='comet-guide-1',source_url='https://www.lego.com/cdn/product-assets/product.bi.core.pdf/6463117.pdf',manual_page=30,scope='Book 2, step35 substeps1-5 and attachment; panel steps1-34 are prerequisite, not part of this lesson.',steps=[])
out=ROOT/'unity/Assets/Yaneodo/Resources/Guide30';out.mkdir(parents=True,exist_ok=True)
for i,(title,instruction,part_label,error_id,repair) in enumerate(texts,1):
    parts=[p for p in comet if p['step_path'][2]<=i] if i<6 else panel
    added=[p['id'] for p in comet if p['step_path'][2]==i] if i<6 else [p['id'] for p in comet]
    errors=[error_id] if error_id!='ALL' else [p['id'] for p in comet]
    center=bounds(comet if i<6 else panel);new=[]
    for p in parts:
        v=[round(x-center[j%3],7) for j,x in enumerate(p['vertices'])]
        new.append(dict(id=p['id'],part_file=p['part_file'],vertices=v,triangles=p['triangles'],base_color=p['base_color']))
    key=f'comet-step-{i:02d}';motion=dict(x=0,y=0,z=-.045 if i<6 else -.07)
    data=dict(schema_version=1,model_key=key,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),units='metres',instruction_mapping_reviewed=True,parts=new,motions=[dict(key='assemble',part_ids=added,start_offset=motion),dict(key='repair',part_ids=errors,start_offset=motion)])
    (ROOT/f'unity/Assets/Yaneodo/Resources/Lego/{key}.json').write_text(json.dumps(data,separators=(',',':')),encoding='utf-8')
    pack['steps'].append(dict(id=f'comet-{i:02d}',index=i,title=title,instruction=instruction,part_label=part_label,repair=repair,model_key=key,normal=f'step-{i:02d}-normal.png',missing=f'step-{i:02d}-missing.png',video=f'step-{i:02d}-repair.mp4',animation_key='repair',part_ids=errors,assembly_part_ids=added,manual_page=30 if i<=4 else 31))
(out/'guide.json').write_text(json.dumps(pack,ensure_ascii=False,indent=2),encoding='utf-8')
dest=ROOT/'assets/guides/comet';dest.mkdir(parents=True,exist_ok=True);(dest/'guide.json').write_text(json.dumps(pack,ensure_ascii=False,indent=2),encoding='utf-8')
print('Six reviewed lesson assets; OMR parts 13; panel prerequisite explicit')
