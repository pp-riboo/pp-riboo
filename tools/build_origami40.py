from pathlib import Path
import json
source=Path(__file__).with_name('build_origami39.py').read_text(encoding='utf-8')
prefix=source[:source.index("plane=create(")]
prefix=prefix.replace("    steps=[]", "    if key=='paper-kite':faces=[dict(p=[np.array(x,float) for x in pts],group=side) for side,pts in [('left',[(-.5,0,0),(0,-.5,0),(0,.5,0)]),('right',[(0,-.5,0),(.5,0,0),(0,.5,0)])]]\n    steps=[]")
exec(prefix)
kite=create('paper-kite','연 모양',.5,[
 ('왼쪽 변 접기','종이를 마름모로 놓고 아래 꼭짓점을 기준으로 왼쪽 변을 가운데로 접어요.',(0,-.5),(-.41421356,.5),(-.5,0),180,None),
 ('오른쪽 변 맞추기','오른쪽 변도 가운데로 접어 길쭉한 연 모양을 만들어요.',(0,-.5),(.41421356,.5),(.5,0),180,None)],[.3,.65,.48])
letter=create('paper-letter','모서리 편지',.5,[
 ('첫 모서리 접기','왼쪽 위 모서리를 종이 중심에 맞춰요.',(-.5,0),(0,.5),(-.5,.5),180,None),
 ('오른쪽 모서리 접기','오른쪽 위 모서리도 중심에 맞춰요.',(0,.5),(.5,0),(.5,.5),180,None),
 ('아래 왼쪽 접기','왼쪽 아래 모서리를 중심으로 접어요.',(-.5,0),(0,-.5),(-.5,-.5),180,None),
 ('마지막 모서리 접기','오른쪽 아래도 접어요. 네 꼭짓점이 중심에서 만나요.',(0,-.5),(.5,0),(.5,-.5),180,None)],[.76,.4,.55])
catalog=ROOT/'unity/Assets/Yaneodo/Resources/catalog39.json';d=json.loads(catalog.read_text(encoding='utf-8'))
for guide in [kite,letter]:
 d['items']=[x for x in d['items'] if x['id']!=guide['id']]
 d['items'].append(dict(id=guide['id'],title=guide['title'],subtitle='정사각형 종이 · '+str(len(guide['steps']))+'단계',category='origami',product_number='',cover='Origami39/'+guide['steps'][-1]['model_key']+'-normal',keywords='종이접기 '+guide['title'],destination='paper'))
catalog.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
print('Added two basic guides, six fold stages')
