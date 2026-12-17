"""Offline laboratory checker for 31146. Accept pixels in RAM, not paths from a client.
Uses the predeclared 39 selection. All conclusions require manual confirmation.
"""
import argparse, contextlib, io, json
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import numpy as np
from PIL import Image,ImageOps

from guide41 import Bad41,track41,after41
from manual41 import OUTPUT,read

MAX_BYTES=12_000_000
NO_AUTO='다음 단계는 직접 선택하세요. 보이지 않는 곳은 확인할 수 없습니다.'
def registry47():
    return read(OUTPUT,'index.json')['stages']
def chosen47():
    from fit39 import recover39,stamp39,readlog39
    from vote39 import confirm39,EXAM39,read09
    from surface38 import init38,latest28
    init38();confirm39()
    spec=readlog39()['chosen']['promising']
    assert stamp39(spec)==read09(EXAM39)['model']
    assert spec['name']=='ordinary'and spec['epoch']==5
    thresholds=spec['metrics']
    return NS(model=recover39(spec),vision=latest28(),tag='39-ordinary-e5',
         gate=dict(ordinary=thresholds['cut'],cautious=thresholds['cautious']))
def read47(raw):
    from observe28 import canvas28
    if not isinstance(raw,(bytes,bytearray))or not 0<len(raw)<=MAX_BYTES:raise Bad41('사진 한 장은 12 MB 이하여야 합니다.')
    try:
        with io.BytesIO(raw)as buf, Image.open(buf,formats=['PNG','JPEG'])as img:
            w,h=img.size
            if min(w,h)<64 or max(w,h)>6*min(w,h) or w*h>25_000_000 or getattr(img,'n_frames',1)!=1:
                raise Bad41('사진의 짧은 쪽은 64픽셀 이상, 전체는 2,500만 화소 이하로 준비하세요.')
            with ImageOps.exif_transpose(img)as upright:
                pixels=np.asarray(upright.convert('RGB'),dtype=np.uint8)
                square,meta=canvas28(pixels)
    except Bad41:raise
    except Exception:raise Bad41('JPEG 또는 PNG 한 장을 확인해 주세요.')from None
    x,y=meta['offset'];w,h=meta['dimensions']
    if square[y:y+h,x:x+w].astype('f').std((0,1)).max()<2.:raise Bad41('초점과 밝기를 확인하고 다시 찍어 주세요.')
    return square,meta
def frames47(files):
    if not isinstance(files,dict)or 'first'not in files or not set(files)<={'first','angle','again'}:
        raise Bad41('처음 사진이 필요합니다.')
    mapping={};images=[];sizes=[]
    for k in ('first','angle','again'):
        if k not in files:continue
        pic,meta=read47(files[k])
        if any(np.array_equal(pic,x)for x in images):raise Bad41('같은 사진은 두 번 쓸 수 없습니다. 다른 각도나 수정 후의 사진을 골라 주세요.')
        mapping[k]=len(images);images.append(pic);sizes.append(meta)
    return mapping,np.stack(images),sizes
def validate47(stage,scope,search,part):
    table=registry47()
    if not isinstance(stage,str)or stage not in table or scope not in ('whole','last')or type(search)is not bool:
        raise Bad41('목표 단계와 검사 범위를 확인해 주세요.')
    allowed=table[stage]['focus'if scope=='last'else'slots']
    if part is not None and (not isinstance(part,str)or part not in allowed):raise Bad41('검사할 범위에 포함된 부품만 선택해 주세요.')
    return table[stage]
def decide47(engine,g,images,o,cameras,scope):
    from surface38 import details38,direct38,colors35,confidence34
    from verify38 import guard38
    width=max(256,g.count+1)
    crops=details38(g,images,o['combined'],cameras)
    context=colors35(crops,width)
    scores=direct38(engine.model,True,context,crops,width)['neighbor']
    risk=dict(**{k:scores[k]for k in ('area','obstruction','wrong')},agreement=context['agreement'])
    verified=guard38(g,engine.tag,scores['confidence'],risk,confidence34(cameras),scores['x'],scores['y'],engine.gate,scope=='last')
    return dict(all=verified,instances=dict(**risk,score=scores['confidence'],x=scores['x'],y=scores['y']))
def picture47(engine,g,info,meta,q,pose,i,requested):
    from verify38 import COMPARE38
    from target41 import orient41
    stage=g.name;core=q['all']
    limit=engine.gate['ordinary']
    def evaluate(code):
        if not code:return None
        r=track41(q,meta,limit,stage,i,code)
        return {k:v for k,v in r.items()if k in ('uid','status','reason','point')}
    number=int(core['number'][i,0]);risk=evaluate(number)
    alarm=bool(core['alert'][i]);reliable=bool(core['pose'][i]>=COMPARE38['minimum_pose'])
    out=evaluate(info['slots'].index(requested)+1)if requested else None
    signal=bool(core['marked'][i])and risk is not None and risk['status']=='SIGNAL'
    # Keep the risk code, pixel and 3D marker together. Never output an unconfirmed position.
    if signal:status='REVIEW_PART'
    elif alarm or not reliable or int(core['supported'][i])==0 or (out and out['status']!='BELOW_THRESHOLD'):status='RETAKE'
    else:status='NO_ALERT'
    uid=risk['uid']if signal else None
    prior=tuple(pose[k][i,0]for k in ('rot','t','focal'))if reliable else None
    focus=uid or requested
    follow=orient41(stage,[info['slots'].index(focus)+1]if focus else g.added,prior)
    return dict(status=status,alert=alarm,suggested=uid,point=risk['point']if signal else None,
             tracked=out,alignment=reliable,estimated_support=int(core['supported'][i]),
             expected=int(core['expected'][i]),view=int(follow),automatic=False)
def analyze47(engine,files,stage='truck-40',scope='last',search=False,part=None,*,include_reference=False):
    info=validate47(stage,scope,search,part)
    mapping,images,sizes=frames47(files)
    from expected38 import model37,fit38
    from reader37 import see37
    from query37 import initialize37
    initialize37()
    report=dict(set='31146',target=stage,scope=scope,model=engine.tag,automatic=False,notice=NO_AUTO)
    if search:
        from guide41 import search41
        visible,obs=search41(images[:1],engine.vision)
        report['visible']=dict(status=visible['status'],stages=[v['stage']for v in visible['candidates']])
        if len(images)>1:obs=see37(images,engine.vision)
    else:obs=see37(images,engine.vision)
    assembly=model37(stage);pose=fit38(assembly,images,obs)
    result=decide47(engine,assembly,images,obs,pose,scope)
    def check(k,p):
        i=mapping[k]
        response=picture47(engine,assembly,info,sizes[i],result,pose,i,p)
        if include_reference:
            # Optional guide geometry. Kept out of the decision and of the command-line report.
            from map55 import reference55
            response['reference']=reference55(assembly,pose,i,sizes[i])
        return response
    first=report['first']=check('first',part)
    target=part or first['suggested']
    checked=first
    if 'angle'in files:
        second=report['angle']=check('angle',target)
        if first['suggested']and second['suggested']:
            outcome='SAME_SITE_REVIEW'if first['suggested']==second['suggested']else'DISAGREE'
        else:
            outcome='ONE_VIEW_ONLY'if first['suggested']or second['suggested']else'UNRESOLVED'
        report['views']=outcome
        if target is None and second['suggested']:target=second['suggested'];checked=second
    if 'again'in files:
        after=report['again']=check('again',target)
        decision=after41(checked,after)
        if report.get('views')=='DISAGREE':decision='REVIEW_DISAGREEMENT'
        elif decision=='SIGNAL_CLEARED_ONLY'and after['status']!='NO_ALERT':decision='POSITION_UNVERIFIED'
        report['recheck']=decision
    report['focus']=target
    return report
def local47(name):
    if '://'in name or name.startswith(('//','\\\\')):raise Bad41('로컬 파일만 지원합니다.')
    path=Path(name)
    try:
        if path.is_symlink()or path.suffix.lower()not in ('.jpg','.jpeg','.png')or not path.is_file()or path.stat().st_size>MAX_BYTES:raise ValueError
        return path.read_bytes()
    except Exception:raise Bad41('사진을 열 수 없습니다. 파일 형식과 크기를 확인해 주세요.')from None
def arguments47():
    parser=argparse.ArgumentParser(prog='inspect47.py',allow_abbrev=False,description='31146 로컬 연구용 사진 검사. 원본, 사진 이름, PC 정보를 기록하지 않습니다.')
    parser.add_argument('--stage',required=True,help='목표 단계. 예 truck-40')
    parser.add_argument('--scope',default='last',choices=['last','whole'],help='현재 단계 또는 조립체 전체')
    parser.add_argument('--image',required=True,help='수정 전 로컬 JPEG·PNG')
    parser.add_argument('--angle',help='수정 전 다른 각도')
    parser.add_argument('--recheck',help='수정 후 재검사')
    parser.add_argument('--part',help='직접 추적할 자리 코드. 예 T113')
    parser.add_argument('--search',action='store_true',help='사진 속 조립 단계 후보도 확인')
    return parser
def main47(argv):
    parser=arguments47()
    if not argv or '-h'in argv or '--help'in argv:parser.print_help();return 0
    try:
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            try:args=parser.parse_args(argv)
            except SystemExit:raise Bad41('입력 형식을 확인해 주세요. --help 로 사용법을 볼 수 있습니다.')from None
            validate47(args.stage,args.scope,args.search,args.part)
            request={k:local47(f)for k,f in [('first',args.image),('angle',args.angle),('again',args.recheck)]if f}
            frames47(request)
            output=analyze47(chosen47(),request,args.stage,args.scope,args.search,args.part)
            text=json.dumps(output,ensure_ascii=False,allow_nan=False,indent=2)
    except Bad41 as err:print(str(err));return 2
    except Exception:print('검사를 완료하지 못했습니다. CUDA, 3D 자료와 모델 파일을 확인해 주세요.');return 3
    print(text);return 0
if __name__=='__main__':raise SystemExit(main47(sys.argv[1:]))
