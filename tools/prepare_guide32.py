"""Author-reviewed official 31040 steps; source STEP groups are not manual steps."""
from pathlib import Path
import json,hashlib
import numpy as np
root=Path(__file__).resolve().parents[1];out=root/'assets/guides/car32'
raw=json.loads((out/'raw-mesh.json').read_text());parts={p['id']:p for p in raw['parts']}
groups=[[7,8],[9,10,11],[13,14],[15,16,17,18],[19],[21,22,23],[25,26,27,28],[29,30,31,32],[34,35],[36,37,38],[40,41,42],[43,44],[46,47,48,49],[50,51,52,53,54,55],[57,58,59],[60,61],[63],[64,65,66],[68,69,70],[71,72],[74,75,76,77,78,79,80,81]]
titles=['차체 바닥 만들기','아래쪽 받침 연결','바퀴 축 두 개','차체를 뒤집고 보강','앞 범퍼 끼우기','빨간 차체 얹기','전조등과 그릴','운전석 바닥과 뒷벽','양옆 차체 연결','뒷벽 받침 쌓기','기둥과 뒤 창문','운전석 시트','앞 창문과 보닛','노란 보조등 네 개','지붕 테두리','보조등 위 고정','루프 랙 올리기','뒤 범퍼 만들기','후미등과 예비 바퀴','안테나와 파란 장치','타이어와 휠 완성']
notes=['돌기가 아래를 향하도록 바닥을 뒤집어 시작해요.','빨간 판 두 개와 검은 브래킷을 밑면에 연결해요.','앞뒤 축이 나란한지 확인해 주세요.','차체를 바로 놓고 노란 판과 회색 판을 끼워요.','회색 범퍼를 앞쪽 연결부에 끼워요.','앞뒤 펜더와 가운데 빨간 판을 눌러요.','브래킷에 그릴·투명 전조등을 붙여 앞에 연결해요.','노란 판·회색 판과 빨간 뒷벽을 더해요.','양옆 빨간 판이 같은 높이인지 확인해요.','검은 브래킷과 작은 판 두 개를 뒤쪽에 끼워요.','기둥 두 개와 검은 투명 창을 연결해요.','베이지색 좌석 두 개를 같은 방향으로 놓아요.','검은 투명 창 두 개와 빨간 보닛을 연결해요.','노란 등 두 개씩을 브래킷에 붙여 앞에 달아요.','검은 타일과 그릴로 지붕 가장자리를 연결해요.','빨간 클립 두 개가 위를 향하게 끼워요.','회색 사다리 모양 루프 랙을 위에 놓아요.','빨간 판과 검은 곡선 두 개로 뒤 범퍼를 만들어요.','빨간 후미등과 가운데 예비 바퀴를 붙여요.','안테나와 파란 장치를 뒤쪽에 달아요.','타이어에 휠을 넣은 뒤 네 바퀴를 축에 끼워요.']
assert sorted(n for g in groups for n in g)==sorted(int(k.split('/')[-1]) for k in parts)
allv=np.concatenate([np.array(p['vertices']).reshape(-1,3) for p in parts.values()]);center=(allv.min(0)+allv.max(0))/2
new=[]
for p in parts.values():
 v=np.array(p['vertices']).reshape(-1,3)-center
 # A sub-pixel seam represents the visible moulded separation between bricks.
 c=(v.min(0)+v.max(0))/2;v=c+(v-c)*.997
 new.append(dict(id=p['id'],part_file=p['part_file'],material_kind='glass' if p['colors'][0] in ('36','40','46','47') else 'plastic',vertices=np.round(v,7).flatten().tolist(),triangles=p['triangles'],base_color=p['base_color']))
asset=dict(schema_version=1,model_key='car-31040',units='metres',source_sha256=raw['source_sha256'],instruction_mapping_reviewed=True,parts=new,motions=[dict(key='repair',part_ids=['root/76','root/77'],start_offset=dict(x=.035,y=0,z=0))])
resource=root/'unity/Assets/Yaneodo/Resources/Lego/car-31040.json';resource.write_text(json.dumps(asset,separators=(',',':')))
steps=[]
for i,(ids,title,note) in enumerate(zip(groups,titles,notes),1):
 offsets=[]
 for n in ids:
  # The first three manual steps work on the underside; side attachments move
  # along their connector axis, not through already-assembled bodywork.
  off=[0,.026,0]
  if i<=3:off=[0,-.026,0]
  if i in (5,7,14):off=[0,0,-.03]
  if i in (18,19,20):off=[0,0,.03]
  if i==21:off=[.03 if n<=77 else -.03,0,0]
  offsets.append(dict(x=off[0],y=off[1],z=off[2]))
 steps.append(dict(index=i,title=title,instruction=note,manual_page=(i+1)//2+1,part_ids=['root/'+str(n) for n in ids],offsets=offsets))
guide=dict(product='31040',title='사막의 오프로드 자동차',model_key='car-31040',parts=65,manual_url='https://www.lego.com/cdn/product-assets/product.bi.core.pdf/6145904.pdf',source_author='Philippe Hurbain / Philo',source_license='CCAL 2.0',scope='Complete primary vehicle; official manual steps 1–21. Alternative vehicles excluded.',instruction_mapping_reviewed=True,ai_validation_available=False,steps=steps)
(out/'guide.json').write_text(json.dumps(guide,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'unity/Assets/Yaneodo/Resources/Guide32').mkdir(exist_ok=True)
(root/'unity/Assets/Yaneodo/Resources/Guide32/car-guide.json').write_text(json.dumps(guide,ensure_ascii=False),encoding='utf-8')
print('65/65 physical parts mapped to official steps 1-21; car AI classification unavailable.')
