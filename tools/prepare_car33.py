"""Build a 21-step car lesson from the reviewed manual mapping, without changing v32."""
from pathlib import Path
import json,copy
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads((ROOT/p).read_text(encoding='utf-8'))
def write(p,d):
 p=ROOT/p;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False),encoding='utf-8')
source=read('assets/guides/car32/guide.json');mesh=read('unity/Assets/Yaneodo/Resources/Lego/car-31040.json')
pack=dict(id='lego-31040-car',title='오프로드 자동차 만들기',product_number='31040',source_url=source['manual_url'],content_version='car33-1',resource_folder='Car33',media_folder='car33',diagnostic_folder='Car33',steps=[])
seen=[]
for s in source['steps']:
 n=s['index'];seen+=s['part_ids'];key=f'car-step-{n:02d}';target=s['part_ids'] if n!=21 else ['root/76','root/77']
 offset=s['offsets'][0] if n!=21 else dict(x=.035,y=0,z=0)
 asset=copy.deepcopy(mesh);asset.update(model_key=key,parts=[p for p in mesh['parts'] if p['id'] in seen],motions=[dict(key='assemble',part_ids=s['part_ids'],start_offset=offset),dict(key='repair',part_ids=target,start_offset=offset)])
 write(f'unity/Assets/Yaneodo/Resources/Lego/{key}.json',asset)
 repair='앞바퀴의 타이어와 휠을 합친 뒤 축에 옆으로 끼워 주세요.' if n==21 else s['instruction']
 pack['steps'].append(dict(id=f'car-{n:02d}',index=n,title=s['title'],instruction=s['instruction'],part_label=f"이번 단계 {len(s['part_ids'])}개 · 누적 {len(seen)}/65개",repair=repair,model_key=key,part_ids=target,assembly_part_ids=s['part_ids'],normal=f'step-{n:02d}-normal.png',missing=f'step-{n:02d}-missing.png',video=f'step-{n:02d}-repair.mp4',animation_key='repair',manual_page=s['manual_page']))
write('assets/guides/car33/guide.json',pack);write('unity/Assets/Yaneodo/Resources/Car33/guide.json',pack)
area=ROOT/'research/car_v33';area.mkdir(exist_ok=True)
for name in ('core.py','run.py','predict.py'):
 text=(ROOT/'research/comet_v31'/name).read_text(encoding='utf-8')
 text=text.replace('comet_v31','car_v33').replace('comet31','car33').replace('comet-v31','car-v33').replace('comet-omr-multiview-1','car-ldraw-multiview-1').replace('known comet stage','known car stage').replace('range(6)','range(21)').replace('one_hot(stage,6)','one_hot(stage,21)').replace('Conv2d(454,64','Conv2d(469,64')
 text=text.replace(" and r['step_id']!='comet-01'",'')
 (area/name).write_text(text,encoding='utf-8')
write('research/car_v33/protocol.json',dict(seed=3301,epochs=35,learning_rate=.0008,batch_size=32,scope='21 reviewed car stages; visible target omissions in synthetic renders only',test_used_for_selection=False,real_photo_approval_validated=False))
print('Prepared 21 car lesson assets and isolated GPU experiment')
