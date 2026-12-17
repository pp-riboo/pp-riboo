"""Search a real manual by step, element, design, or LDraw/Rebrickable part. No approval or pose inferred."""
from catalog19 import *
from functools import lru_cache
import argparse
STAGE19=HOME19/'validated.json'
COLORS19={
    # Rebrickable id, display label, reference (opaque swatch), LDraw code if different.
    '0':('검정','1B2A34',0),'4':('빨강','B40000',4),'15':('흰색','F4F4F4',15),
    '19':('황갈색','D7BA8C',19),'36':('투명 빨강','C91A09',36),'47':('투명','FCFCFC',47),
    '71':('밝은 회색','969696',71),'72':('짙은 회색','646464',72),'80':('은색','767676',80),
    '182':('투명 주황','F08F1C',57),'322':('하늘색','68C3E2',322)}
NP19=BODY19/'meshes-extended.npz'
DEF19=BODY19/'meshes-extended.json'
TABLE19=HOME19/'31146.csv'
def inputs19():
    return dict(icons=sha09(RETRIEVED19),elements=sha09(PUBLIC19),local_inventory=sha09(BODY19/'inventory.json'),
       parts=sha09(DEF19),vertices=sha09(NP19),program=sha09(A/'manual19.py'),catalog=sha09(A/'catalog19.py'))
def make19():
    raw=check19();ref=read09(PUBLIC19);lib=read09(DEF19)
    parts=lib['parts']
    assert ref['held']==sha09(RETRIEVED19)
    assert set(ref['links'])==set(raw['inventory'])
    stock=read09(BODY19/'inventory.json')
    expected={(z['part_num'],z['color_id']):int(z['quantity'])for z in stock if z['is_spare']=='False'}
    inv={};actual={}
    for k,row in raw['inventory'].items():
        part=ref['links'][k];p=part['part'];c=part['color']
        assert re.fullmatch(r'[0-9]+[a-z]*',p)and (p,c)not in actual
        actual[p,c]=row['qty']
        name,rgb,ld=COLORS19[c]
        ok=p in parts
        if ok:assert parts[p]['colors'][c]==row['qty']
        inv[k]=dict(element=k,part=p,design=part['design'],color=c,ldraw_color=ld,color_name=name,rgb=rgb,
             source=link19(BACK19,row['page']),qty=row['qty'],mesh=p+'.dat'if ok else None,
             dimensions_mm=parts[p]['dimensions_mm']if ok else None,steps=[])
    assert actual==expected and len(actual)==len(stock)==119
    assert compare_count19(raw)==dict(extra={},missing={},matched=270,total=270)
    stages={};running=0
    for key,record in raw['steps'].items():
        entries=[]
        for p in record['parts']:
            number=p['element'];n=p['qty']
            entries.append(dict(element=number,qty=n,region_pdf=p['region'],gap=p['margin']))
            inv[number]['steps'].append(dict(id=key,qty=n))
            running+=n
        no_shape=[q['element']for q in entries if inv[q['element']]['mesh']is None]
        stage='no_callout'if not entries else'unavailable'if len(no_shape)==len(entries)else'partial_tray'if no_shape else'tray'
        pages=[record['page'],*record.get('continuations',[])]
        stages[key]=dict(id=key,component=key.split('-')[0],manual_step=record['step'],pages=pages,
           sources=[link19(MAIN19,p)for p in pages],items=entries,cumulative_count=running,status=stage,
           unresolved=no_shape,assembly_pose=False,photo_approval=False)
    assert running==270
    for k,v in inv.items():assert v['qty']==sum(q['qty']for q in v['steps'])
    return dict(schema=1,source=inputs19(),product='31146',variant='main',steps=stages,catalog=inv,
         source_urls=[ref['site'],lib['source'],lib['tracker_source']],
         scope='Official illustrated callouts + Rebrickable element/color IDs + project LDraw parts. Parts shown separately. No inference of pose or full assembly from position on paper. Quantity is total per callout. Color swatches approximate, transparent and metal finishes not simulated.',approval=False)
@lru_cache(1)
def guide19():
    z=read09(STAGE19)
    assert z==make19()
    return z
def step19(key,g=None):
    guide=g or guide19()
    if key not in guide['steps']:raise ValueError('unknown stage')
    row=guide['steps'][key]
    return {**row,'items':[dict(guide['catalog'][v['element']],qty=v['qty'],region_pdf=v['region_pdf'])for v in row['items']]}
def find19(kind,token,g=None):
    guide=g or guide19()
    if kind not in ('part','element','design'):raise ValueError('field')
    if not re.fullmatch(r'[0-9]{1,8}[a-z]{0,2}',token):raise ValueError('identifier')
    return [v for v in guide['catalog'].values()if v[kind]==token]
def csv19data(g):
    out=io.StringIO(newline='')
    table=csv.writer(out)
    table.writerow(['구분','단계','설명서 쪽','색상별 번호','공식 디자인','부품표 번호','색상','개수','3D 부품','설명서','부품표'])
    for key in g['steps']:
        stage=step19(key,g)
        base=['트럭'if key.startswith('truck')else'헬리콥터',stage['manual_step'],' · '.join(map(str,stage['pages']))]
        link=stage['sources'][0]
        if not stage['items']:
            table.writerow(base+['','','','추가 부품 표시 없음',0,'',link,'']);continue
        for b in stage['items']:
            table.writerow(base+[b['element'],b['design'],b['part'],b['color_name'],b['qty'],b['mesh']or'자료 없음',link,b['source']])
    return out.getvalue().encode('utf-8-sig')
def write19(p,content,base=HOME19):
    if p.is_symlink()or p.parent.is_symlink()or p.resolve().parent!=base.resolve()or not p.resolve().is_relative_to(P.resolve()):raise ValueError('output')
    if not p.exists():
        with p.open('xb')as f:f.write(content)
    assert p.read_bytes()==content
def print19(item):
    print(item['color_name'],item['qty'],'개  |  색상별 번호',item['element'],' |  디자인',item['design'],' |  부품표',item['part'],' |  3D',item['mesh']or'미확보')
def command19():
    parser=argparse.ArgumentParser(description='31146 기본 모형. 준비할 부품을 확인한다. 사진 승인 및 설치 좌표는 다루지 않는다.')
    sub=parser.add_subparsers(dest='task',required=True)
    sub.add_parser('build')
    p=sub.add_parser('step');p.add_argument('key');p.add_argument('--tray',action='store_true')
    for action in ['part','element','design']:sub.add_parser(action).add_argument('token')
    args=parser.parse_args()
    if args.task=='build':
        g=make19();frozen_file(STAGE19,g);write19(TABLE19,csv19data(g))
        print('31146',len(guide19()['steps']),len(g['catalog']),Counter(z['status']for z in g['steps'].values()))
        return
    if args.task=='step':
        try:r=step19(args.key)
        except ValueError:parser.error('truck-01 ~ truck-63 또는 helicopter-01 ~ helicopter-33')
        print(r['id'],'·',' · '.join(str(p)+'쪽'for p in r['pages']))
        for s in r['sources']:print(s)
        for row in r['items']:print19(row)
        if not r['items']:print('새 부품 표시가 없습니다. 설명서의 연결 그림을 확인하세요.')
        if args.tray and r['status']=='unavailable':
            print('첨부할 3D 형상이 없습니다. 위 설명서에서 확인하세요.')
        if args.tray and r['status']in ('partial_tray','tray'):
            from tray19 import export19
            print('준비용 부품만 펼쳐 보기',export19(args.key)['file'])
            if r['unresolved']:print('형상을 확보하지 못해 제외한 색상별 번호',*r['unresolved'])
    else:
        try:rows=find19(args.task,args.token)
        except ValueError:parser.error('부품 번호 형식을 확인하세요.')
        if not rows:parser.error('31146 주 설명서에서 확인하지 못한 번호입니다.')
        for row in rows:
            print19(row)
            for k in row['steps']:
                print(' ',k['id'],k['qty'],'개',step19(k['id'])['sources'][0])
    print('준비용 목록입니다. 부품의 설치 여부와 위치는 별도 확인이 필요합니다.')
if __name__=='__main__':command19()
