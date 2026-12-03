"""Author paper meshes and hinge motions. No downloaded diagram or invented photo labels."""
from pathlib import Path
import math,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'unity/Assets/Yaneodo/Resources/Origami39';OUT.mkdir(parents=True,exist_ok=True)
def clip(poly,a,b,side):
    output=[]
    def d(v):return ((b[0]-a[0])*(v[1]-a[1])-(b[1]-a[1])*(v[0]-a[0]))*side
    for p,q in zip(poly,poly[1:]+poly[:1]):
        dp,dq=d(p),d(q)
        if dp>=-1e-8:output.append(p)
        if (dp>1e-8 and dq<-1e-8) or (dp<-1e-8 and dq>1e-8):output.append(p+(q-p)*dp/(dp-dq))
    if len(output)<3:return []
    area=sum(np.linalg.norm(np.cross(output[i]-output[0],output[i+1]-output[0])) for i in range(1,len(output)-1))
    return output if area>1e-7 else []
def rotate(v,a,b,angle):
    axis=(b-a)/np.linalg.norm(b-a);t=math.radians(angle);x=v-a
    return a+x*math.cos(t)+np.cross(axis,x)*math.sin(t)+axis*np.dot(axis,x)*(1-math.cos(t))
def create(key,title,halfheight,commands,color):
    faces=[dict(p=[np.array(x,float) for x in pts],group=side) for side,pts in [('left',[(-.5,-halfheight,0),(0,-halfheight,0),(0,halfheight,0),(-.5,halfheight,0)]),('right',[(0,-halfheight,0),(.5,-halfheight,0),(.5,halfheight,0),(0,halfheight,0)])]]
    steps=[]
    for n,(caption,tip,a2,b2,seed,angle,group) in enumerate(commands,1):
        a=np.array([*a2,0.]);b=np.array([*b2,0.]);side=1 if np.cross(b-a,np.array([*seed,0])-a)[2]>0 else -1;pieces=[]
        for f in faces:
            if group and f['group']!=group:pieces.append({**f,'moving':False});continue
            for sg,moving in [(side,True),(-side,False)]:
                poly=clip(f['p'],a,b,sg)
                if poly:pieces.append(dict(p=poly,group=f['group'],moving=moving))
        assert any(f['moving'] for f in pieces)
        scale=.15
        asset=dict(schema_version=1,model_key=f'{key}-{n:02}',axis_from=(a*scale).tolist(),axis_to=(b*scale).tolist(),angle=angle,color=color,
                   faces=[dict(vertices=np.array(f['p']).flatten().tolist(),moving=f['moving']) for f in pieces],units='metres',authored=True)
        for f in asset['faces']:f['vertices']=[x*scale for x in f['vertices']]
        (OUT/f'{key}-{n:02}.json').write_text(json.dumps(asset,separators=(',',':')),encoding='utf-8')
        wrong=[];wa=a+np.array([.07,0,0]);wb=b+np.array([.07,0,0])
        if abs(b[1]-a[1])<.01:wa=a+np.array([0,.07,0]);wb=b+np.array([0,.07,0])
        for f in faces:
            if group and f['group']!=group:wrong.append(dict(vertices=(np.array(f['p'])*scale).flatten().tolist(),moving=False));continue
            for sg,moving in [(side,True),(-side,False)]:
                pp=clip(f['p'],wa,wb,sg)
                if pp:wrong.append(dict(vertices=(np.array(pp)*scale).flatten().tolist(),moving=moving))
        variant={**asset,'model_key':asset['model_key']+'-crease-error','axis_from':(wa*scale).tolist(),'axis_to':(wb*scale).tolist(),'faces':wrong}
        (OUT/(variant['model_key']+'.json')).write_text(json.dumps(variant,separators=(',',':')),encoding='utf-8')
        steps.append(dict(id=f'{key}-{n:02}',title=caption,instruction=tip,model_key=asset['model_key'],index=n,normal=f'{key}-{n:02}-normal'))
        faces=[dict(p=[rotate(v,a,b,angle) if f['moving'] else v.copy() for v in f['p']],group=f['group']) for f in pieces]
    pack=dict(id=key,title=title,category='origami',content_status='basic_guide',final_project_selection=False,steps=steps,source='Project-authored geometry and instructions for basic folds',color=color)
    (OUT/f'{key}.json').write_text(json.dumps(pack,ensure_ascii=False,indent=2),encoding='utf-8')
    return pack
plane=create('paper-plane','종이비행기',.7,[
 ('왼쪽 모서리 접기','세로 중앙을 짚고, 왼쪽 위 모서리를 가운데로 접어요.',(-.5,.2),(0,.7),(-.5,.7),180,None),
 ('오른쪽도 똑같이','오른쪽 위 모서리도 가운데에 맞춰요. 두 변이 만나요.',(0,.7),(.5,.2),(.5,.7),180,None),
 ('왼쪽을 한 번 더','왼쪽 바깥 변을 가운데로 좁혀 접어요.',(-.5,-.3),(0,.7),(-.5,0),180,None),
 ('오른쪽을 한 번 더','오른쪽도 같은 폭으로 접어 뾰족한 앞부분을 만들어요.',(0,.7),(.5,-.3),(.5,0),180,None),
 ('가운데에서 반으로','접은 부분이 안쪽으로 오도록 세로 중앙에서 반으로 접어요.',(0,-.7),(0,.7),(-.4,-.4),180,None),
 ('첫 날개 펼치기','가운데 몸통을 조금 남기고 한쪽 날개를 옆으로 펼쳐요.',(.08,-.7),(.08,.7),(.3,-.5),90,'left'),
 ('반대쪽 날개 펼치기','반대 날개도 같은 높이로 펼치면 비행기가 돼요.',(.08,-.7),(.08,.7),(.3,-.5),-90,'right')],[.32,.55,.83])
house=create('paper-house','작은 집',.5,[
 ('아랫부분 접기','정사각형 종이의 아래쪽 4분의 1을 위로 접어요.',(-.5,-.25),(.5,-.25),(0,-.5),180,None),
 ('왼쪽 지붕 만들기','왼쪽 위 모서리를 안으로 접어 지붕의 경사를 만들어요.',(-.5,0),(0,.5),(-.5,.5),180,None),
 ('오른쪽 지붕 맞추기','오른쪽도 대칭으로 접어요. 꼭대기와 두 경사를 맞춰요.',(0,.5),(.5,0),(.5,.5),180,None)],[.84,.43,.22])
(OUT/'guides.json').write_text(json.dumps(dict(items=[plane,house]),ensure_ascii=False,indent=2),encoding='utf-8')
print('Authored',sum(len(x['steps']) for x in [plane,house]),'fold stages')
