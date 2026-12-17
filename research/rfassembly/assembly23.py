"""A stage is the assembly shown in that panel. Keep a unique slot for every repeated part and a list of the current additions."""
from helicopter23 import *
from truck23 import truck23
from contacts23 import contacts23,clashes23,components23
from look23 import preview23
from scene14 import asset14,validate14
from pathlib import Path
from copy import deepcopy
import argparse,struct
GEOMETRY23=S23/'assembly.json'
ARCHIVE23=S23/'stages'
RECORD23=S23/'collection.json'
BUILDS23={'truck':63,'helicopter':33}
WARNING23='Independently reconstructed, approximate part poses. 67687 uses a visual proxy, 66897 a tracker part. Do not treat these as calibrated photographs or auto-approved positions.'
@lru_cache(2)
def object23(section):
    if section=='truck':m=truck23()
    elif section=='helicopter':m=helicopter23()
    else:raise ValueError('unknown subassembly')
    for row in m.all:
        row['uid']=('T'if section=='truck'else'H')+str(row['id']).zfill(3)
        row['section']=section
    return m
def keys23():
    return [f'{k}-{i:02}'for k,n in BUILDS23.items()for i in range(1,n+1)]
def parse23(stage):
    if stage not in keys23():raise ValueError('step is outside the official 31146 booklet')
    s,j=stage.split('-')
    return s,int(j)
def loaded23():
    # Resting pose only. Skids touch both white tiles, nose points in the truck's travel direction.
    whole=deepcopy(object23('truck').all)
    yaw=Y23(180)
    for q in object23('helicopter').all:
        d=deepcopy(q)
        d['center']=(yaw@d['center']+np.array([-346.,-103.5,0.])).round(6).tolist()
        d['rot']=(yaw@np.float64(d['rot']).reshape(3,3)).round(9).reshape(-1).tolist()
        whole.append(d)
    return whole
def stage23(stage):
    s,j=parse23(stage)
    if stage=='helicopter-33':rows=loaded23()
    else:rows=deepcopy(object23(s).active(j))
    for i,x in enumerate(rows,1):x['index']=i
    assert len(rows)==len({row['uid']for row in rows})
    return rows
def emphasis23(stage,rows):
    s,j=parse23(stage)
    if stage=='helicopter-33':return [r['index']for r in rows if r['section']=='helicopter']
    if stage=='truck-63':return [r['index']for r in rows if r['step']>=42]
    if stage=='truck-51':return [r['index']for r in rows if r['module']=='deck']
    return [r['index']for r in rows if r['joined_on']==j or r['step']==j]
def package23(stage):
    s,j=parse23(stage);rows=stage23(stage)
    a=case23(rows,j,s)
    a.current=emphasis23(stage,rows)
    a.ids=[row['uid']for row in rows]
    assert a.key==stage and a.current
    return a
def instructions23(stage):
    s,j=parse23(stage)
    if stage in ['helicopter-33','truck-63']:return '모형을 합쳐요'
    if not step19(stage)['items']:return '만든 부분을 연결해요'
    return '강조된 부품을 붙여요'
def views23(stage):
    s,j=parse23(stage)
    if s=='truck':
        if j in (3,43,48):return (144,-30,180)
        if 20<=j<27:return (35,32,0)
        if 34<=j<=38:return (28,30,0)
        return (36 if j<=29 else 216,31,0)
    if j in (7,8,12):return (144,-29,180)
    if j==33:return (216,24,0)
    return (36,28,0)
def file23(path,raw):
    if path.resolve()!=path or not path.is_relative_to(S23)or path.is_symlink():raise ValueError('unsafe destination')
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.is_file():
        with path.open('xb')as f:f.write(raw)
    if path.read_bytes()!=raw:raise ValueError('output exists with differing bytes')
    return sha09(path)
def describe23(stage):
    rows=stage23(stage)
    pre=step19(stage)
    active=emphasis23(stage,rows)
    assert {row['element']for row in rows if row['key']==stage}=={b['element']for b in pre['items']}
    assert Counter(r['element']for r in rows if r['key']==stage)=={b['element']:b['qty']for b in pre['items']}
    assert all(0<i<=len(rows)for i in active)
    return dict(n=len(rows),pages=pre['pages'],active=[rows[i-1]['uid']for i in active],
        slots=[r['uid']for r in rows],new=len([q for q in rows if q['key']==stage]),focus=instructions23(stage),
        proxies=[r['uid']for r in rows if r['source']=='proxy'],pre_release=[r['uid']for r in rows if r['source']=='tracker'])
def site23():
    return dict(source=sha09(STAGE19),public=REV23,files={q:sha09(A23/(q+'.py'))for q in [
        'assembly23','contacts23','truck23','helicopter23','layout23','connect23','look23','omrshape10','scene14']},
        parents={k:sha09(CAT23/k)for k in SOURCES23},
        scope=WARNING23,part_count=270,product='31146',model='main',allows_approval=False,authored=True,
        original={s:object23(s).all for s in BUILDS23},loading=dict(rotate_y=180,translation=[-346.,-103.5,0.],unit='LDU',method='illustrative resting configuration'),
        stages={key:describe23(key)for key in keys23()})
def asset23(c,slot=None):
    raw=asset14(c,slot)
    l=struct.unpack_from('<I',raw,12)[0]
    data=json.loads(raw[20:20+l]);tail=raw[20+l:]
    data['asset']['generator']='Riboo local assembly 23'
    data['asset']['extras']['model']=WARNING23
    data['extras'].update(stage=c.key,source_pages=step19(c.key)['pages'],photo_verified=False,official_model=False)
    for node,r in zip(data['nodes'],c.rows,strict=True):
        node['name']=r['uid']+' '+r['part']+' '+r['element']
        node['extras'].update(slot_id=r['uid'],element=r['element'],booklet_step=r['key'],origin=r['source'],color=r['color'],
             approximate=bool('caution'in r or r['source']!='ldraw'))
    content=json.dumps(data,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode('utf8')
    content+=b' '*((-len(content))%4)
    return struct.pack('<4sIIII',b'glTF',2,20+len(content)+len(tail),len(content),0x4e4f534a)+content+tail
def checkasset23(data,c,slot=None):
    z=validate14(data,c,slot)
    assert not z['animation']
    l=struct.unpack_from('<I',data,12)[0]
    raw=data[20:20+l];meta=json.loads(raw)
    assert meta['extras']['stage']==c.key and not meta['extras']['approved']
    assert not any(k in meta for k in ('images','textures','cameras'))
    assert all('uri'not in buf for buf in meta['buffers'])
    assert not re.search(br'(?<![a-zA-Z])[a-zA-Z]:[\\/]|/Users/|@[\w.-]+\.\w+|\\AppData\\|/home/',raw,re.I)
    assert [node['extras']['slot_id']for node in meta['nodes']]==c.ids
    assert [i for i,k in enumerate(meta['nodes'],1)if k['extras']['added']]==c.current
    assert [k['extras']['origin']for k in meta['nodes']]==[r['source']for r in c.rows]
    return z
def export23(stage,mark=None):
    c=package23(stage)
    if mark and (mark not in c.ids or not re.fullmatch('[HT][0-9]{3}',mark)):raise ValueError('invalid marker for this step')
    slot=c.ids.index(mark)+1 if mark else None
    path=(S23/'guide'if slot else ARCHIVE23)/(stage+('-'+mark if slot else'')+'.glb')
    data=asset23(c,slot);h=file23(path,data)
    result=checkasset23(path.read_bytes(),c,slot)
    result.update(glb=path.relative_to(A23).as_posix(),hash=h,selected=mark,observed_placement=False)
    return result
def batch23():
    record=site23()
    assert len(record['stages'])==96 and sum(s['new']for s in record['stages'].values())==270
    assert set(guide19()['steps'])==set(record['stages'])
    assert len({q['uid']for q in loaded23()})==270
    frozen_file(GEOMETRY23,record)
    out={}
    for i,stage in enumerate(keys23(),1):
        out[stage]=export23(stage)
        if i%24==0:print('verified',i,'stages, current',stage,out[stage]['slots'],flush=True)
    assert out['truck-63']['slots']==188 and out['helicopter-32']['slots']==82 and out['helicopter-33']['slots']==270
    frozen_file(RECORD23,dict(schema=1,manual=sha09(GEOMETRY23),models=out,approval=False))
    print('files',len(out),'bytes',sum(q['byte_length']for q in out.values()))
def cli23():
    a=argparse.ArgumentParser(description='31146 연구용 조립 배치. 그림과 대조할 수 있고 사진 판정에는 쓰지 않습니다.')
    a.add_argument('stage',help='truck-01 ~ truck-63, helicopter-01 ~ helicopter-33, build')
    a.add_argument('--slot',help='T025 또는 H007과 같은 선택 표시')
    args=a.parse_args()
    if args.stage=='build':batch23();return
    if args.stage not in keys23():a.error('unknown step key')
    scene=package23(args.stage)
    if args.slot and args.slot not in scene.ids:a.error('selected part not shown')
    print(json.dumps(export23(args.stage,args.slot),ensure_ascii=False))
    print('이번 조립에서 표시하는 부품과 설명서 쪽')
    for i in scene.current:
        q=scene.rows[i-1]
        if args.slot and args.slot!=q['uid']:continue
        print(q['uid'],q['design'],q['element'],q['page'],q['source'])
if __name__=='__main__':cli23()
