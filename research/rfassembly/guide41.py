"""Read-only local 31146 research inspector. Export only public geometry, never the query.
'Search' estimates what is visible. 'Stage' is a goal explicitly selected by the person.
"""
import os,sys,io,argparse,contextlib,json
from pathlib import Path
ROOT41=Path(__file__).resolve().parent
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',DO_NOT_TRACK='1',WANDB_MODE='disabled',
                  PYTHONDONTWRITEBYTECODE='1',TRANSFORMERS_OFFLINE='1')
for key,name in [('TORCH_HOME','torch'),('MPLCONFIGDIR','mpl')]:
    os.environ.setdefault(key,str(ROOT41/'private'/name))
TEXT41='연구용 비교입니다. 표시가 없어도 가림이나 사진 밖의 부품은 확인되지 않습니다. 다음 단계는 직접 선택해 주세요.'
REMIND41='같은 조립을 다른 방향에서 다시 찍어 주세요. 예시와 비슷하게 맞추고 조립체 전체와 확인할 자리를 함께 담아 주세요.'
class Bad41(ValueError):pass
class Args41(argparse.ArgumentParser):
    def error(self,message):raise Bad41('입력 형식을 확인해 주세요.')
def parser41():
    p=Args41(prog='guide41.py',allow_abbrev=False,description='31146 설명서 검색과 부품별 확인. 사진은 로컬에서만 읽습니다.')
    p.add_argument('--stage',help='목표 단계 truck-01~63, helicopter-01~33')
    p.add_argument('--image',help='로컬 JPEG 또는 PNG 한 장')
    p.add_argument('--search',action='store_true',help='현재 보이는 단계 후보 3개도 검색')
    p.add_argument('--scope',choices=['whole','last'],default='whole',help='whole은 조립 전체, last는 지금 단계의 부품만 검사')
    p.add_argument('--angle',help='수정하기 전 같은 조립체를 다른 각도에서 찍은 사진')
    p.add_argument('--recheck',help='같은 목표로 수정 후 별도로 찍은 사진')
    p.add_argument('--part',help='부품 자리 코드. 예 T025. 사진 없이도 사용 가능')
    p.add_argument('--sample',type=int,choices=range(6),help='해당 단계의 비교용 합성 이미지 순번')
    p.add_argument('--again-sample',type=int,choices=range(6))
    p.add_argument('--angle-sample',type=int,choices=range(6))
    return p
def validate41(args):
    from target41 import references41
    stages=references41()['stages']
    if args.stage is not None and args.stage not in stages:raise Bad41('31146의 유효한 단계가 필요합니다.')
    if any(k is not None for k in (args.sample,args.again_sample,args.angle_sample))and (args.image or args.angle or args.recheck or not args.stage):
        raise Bad41('합성 예시는 목표 단계를 지정하고 실사진과 분리해 사용해 주세요.')
    if (args.angle or args.recheck)and not args.image or (args.angle_sample is not None or args.again_sample is not None)and args.sample is None:
        raise Bad41('처음 사진도 넣어 주세요.')
    if (args.part or args.angle or args.recheck or args.scope=='last')and not args.stage:raise Bad41('목표 단계를 먼저 골라 주세요.')
    if args.part and args.part not in stages[args.stage]['slots']:raise Bad41('해당 단계에 포함된 부품 자리 코드를 골라 주세요.')
    if args.scope=='last'and args.part and args.part not in stages[args.stage]['focus']:
        raise Bad41('앞 단계 부품은 전체 검사에서 선택해 주세요.')
    if not args.image and args.sample is None and (args.search or not args.stage):raise Bad41('검색할 사진이나 확인할 단계를 지정해 주세요.')
def read41(path):
    import numpy as np
    from PIL import Image,ImageOps
    from observe28 import canvas28
    # No network locations, archive entries, globs or URLs.
    if not path or str(path).startswith(('//','\\\\'))or '://'in str(path):raise Bad41('로컬 사진 한 장을 지정해 주세요.')
    try:
        p=Path(path)
        if p.suffix.lower()not in ('.png','.jpg','.jpeg')or p.is_symlink()or not p.is_file()or p.stat().st_size>32_000_000:raise ValueError
        with p.open('rb')as f,Image.open(f,formats=['PNG','JPEG'])as pic:
            w,h=pic.size
            if min(w,h)<64 or max(w,h)>6*min(w,h)or w*h>36_000_000 or getattr(pic,'n_frames',1)!=1:raise ValueError
            with ImageOps.exif_transpose(pic)as upright:
                rgb=np.asarray(upright.convert('RGB'),dtype='u1')
    except Exception:raise Bad41('사진을 읽지 못했습니다. 32 MB 이하의 로컬 JPEG·PNG 한 장을 확인해 주세요.')from None
    return canvas28(rgb)
def frames41(args):
    import numpy as np
    from observe28 import canvas28
    if args.sample is not None:
        from trial40 import open40
        batch=open40(args.stage)
        if batch is None:raise Bad41('부품이 한 개뿐인 단계는 비교용 누락 이미지가 없습니다.')
        frames=[canvas28(batch[k])for k in (args.sample,args.angle_sample,args.again_sample)if k is not None]
    else:
        frames=[read41(k)for k in (args.image,args.angle,args.recheck)if k]
    for pic,meta in frames:
        x,y=meta['offset'];w,h=meta['dimensions']
        if pic[y:y+h,x:x+w].astype('f').std(axis=(0,1)).max()<2.:
            raise Bad41('화면에서 조립체 윤곽을 구분하기 어렵습니다. 밝기와 초점을 확인해 주세요.')
    # A small new part may occupy a tiny fraction of the picture. A frame-wide error cutoff
    # rejects valid local changes. Equality is checked on decoded, oriented model inputs.
    # Distinct pixels alone never certify a repair or a separate acquisition.
    if any(np.array_equal(u[0],v[0])for i,u in enumerate(frames)for v in frames[:i]):
        raise Bad41('같은 사진으로는 재검사할 수 없습니다. 부품을 확인한 후 새로 찍어 주세요.')
    return np.stack([x[0]for x in frames]),[x[1]for x in frames]
def norm41(meta,x,y):
    a,b=meta['offset'];w,h=meta['dimensions']
    u=(x+.5-a)/w;v=(y+.5-b)/h
    if not (0<=u<=1 and 0<=v<=1):return None
    return [round(float(u),6),round(float(v),6)]
def item41(stage):
    from target41 import references41,read09,S41,sha09,A
    m=references41()['stages'][stage]
    assert sha09(A/m['assembly'])==m['integrity']
    camera=read09(S41/'camera-cards.json')
    assert camera['algorithm']==sha09(A/'target41.py')
    return dict(stage=stage,pages=m['pages'],assembly=m['assembly'],new_slots=m['focus'],
                slots=len(m['slots']),reference_view=camera['stages'][stage])
def detail41(stage,number,pose=None):
    from target41 import return41,follow41,sha09,A
    ref=follow41(stage,number)
    assert sha09(A/ref['correct'])==ref['digest']
    if ref['animation']:assert sha09(A/ref['animation'])==ref['animation_sha']
    task=return41(stage,number,pose)
    task['note']='주황색은 확인할 자리입니다. 조립 설명서의 색상·모양·방향과 비교해 주세요.'
    if task['installed_at']!=stage:task['note']+=' 처음 끼운 단계의 설명서를 엽니다. 뒤에 끼운 부품도 살펴보세요.'
    if task['source']=='proxy':task['note']+=' 일부 형상은 대체 부품으로 근사했습니다.'
    if task['animation']:task['note']+=' 움직임은 예상 진입 방향을 나타냅니다.'
    else:task['note']+=' 진입 방향이 확실하지 않아 완성 위치만 보여 드립니다.'
    return task
def search41(pics,net):
    from query37 import predict37,sort37,readchoice37,book37
    result=predict37('build',pics,net)
    key,cut=readchoice37()
    order,gaps=sort37(result.scores[key]);names=book37('build')
    options=[item41(names[int(j)])for j in order[0,:3]]
    return dict(status='SUGGEST'if gaps[0]>cut else 'CHOOSE_MANUALLY',candidates=options,
                text='현재 사진과 비슷한 단계입니다. 만들려던 단계는 별도로 선택해 주세요.'),result.obs
def track41(report,meta,threshold,stage,i,j):
    from verify38 import COMPARE38
    from target41 import follow41
    inst=report['instances'];main=report['all']
    row=follow41(stage,j);cfg=COMPARE38
    score=float(inst['score'][i,j])
    marker=norm41(meta,inst['x'][i,j],inst['y'][i,j])
    reasons=[]
    if main['pose'][i]<cfg['minimum_pose']:reasons.append('pose')
    if inst['area'][i,j]<cfg['min_area']:reasons.append('small')
    if not 0<=inst['obstruction'][i,j]<=cfg['max_occlusion']:reasons.append('occlusion')
    if not 0<=inst['wrong'][i,j]<=cfg['max_outlier']:reasons.append('registration')
    if score<0 or marker is None:reasons.append('outside')
    if row['source']=='proxy':reasons.append('substitute')
    status='NOT_VISIBLE'if reasons else 'SIGNAL'if score>=threshold else 'BELOW_THRESHOLD'
    return dict(uid=row['uid'],status=status,reason=reasons,point=marker if status=='SIGNAL'else None,
                signal=round(score,6)if score>=0 else None)
def assess41(stage,meta,report,pose,cut,i,requested=None):
    from target41 import references41,orient41,image41,model37
    from verify38 import COMPARE38
    idx=references41()['stages'][stage]['slots']
    key=report['all']
    marked=bool(key['marked'][i]);alert=bool(key['alert'][i])
    number=int(key['number'][i,0])
    risk=track41(report,meta,cut,stage,i,number)if number else None
    r,t,f=[pose[k][i,0]for k in ('rot','t','focal')]
    direction=(r,t,f)if key['pose'][i]>=COMPARE38['minimum_pose']else None
    guide=None
    good=marked and risk is not None and risk['status']=='SIGNAL'
    tracked=track41(report,meta,cut,stage,i,idx.index(requested)+1)if requested else None
    if good:
        state='REVIEW_PART'
        text='정상 모형과 차이가 의심되는 자리입니다. 누락 여부와 부품 방향을 직접 확인해 주세요.'
        guide=detail41(stage,number,direction)
    elif alert or direction is None or not int(key['supported'][i])or tracked and tracked['status']!='BELOW_THRESHOLD':
        state='RETAKE';text=REMIND41
    else:
        state='NO_ALERT';text='이번 사진에서 기준을 넘는 신호가 없습니다. 정상 조립이 확인된 것은 아닙니다.'
    if guide:preview=guide['reference_view']
    elif requested:preview=detail41(stage,idx.index(requested)+1,direction)['reference_view']
    else:
        ids=model37(stage).added
        preview=image41(stage,ids,orient41(stage,ids,direction))
    return dict(status=state,message=text,alert=alert,goal=stage,
        supported=int(key['supported'][i]),expected=int(key['expected'][i]),tracked=tracked,
        suggested=risk['uid']if good else None,point=risk['point']if good else None,
        guide=guide,camera_example=preview,
        quality='supported'if direction else 'uncertain',automatic=False)
def after41(before,after):
    target=after['tracked']
    if not target:return 'NO_PREVIOUS_POSITION'
    if target['status']=='NOT_VISIBLE':return 'POSITION_UNVERIFIED'
    if target['status']=='SIGNAL':return 'SIGNAL_REMAINS'
    if after['alert']:return 'CHECK_OTHER_POSITION'
    if before['suggested']!=target['uid']:return 'MANUAL_POSITION_ONLY'
    return 'SIGNAL_CLEARED_ONLY'
def execute41(args,eng=None):
    from target41 import references41
    validate41(args)
    stage=args.stage
    payload=dict(product='31146',automatic=False,notice=TEXT41,
                 source='generated'if args.sample is not None else 'local_input'if args.image else 'reference')
    if stage:
        payload['goal']=item41(stage)
        if args.part:payload['manual_lookup']=detail41(stage,references41()['stages'][stage]['slots'].index(args.part)+1)
    if not args.image and args.sample is None:return payload
    pics,info=frames41(args)
    from verify38 import engines38,setting35,model37,results38,fit38,original38
    from query37 import see37,initialize37
    if eng is None:eng=engines38([setting35('color')[0]])
    initialize37()
    payload['model']=eng.primary
    if args.search or not stage:
        payload['visible_stage'],obs=search41(pics[:1],eng.net)
        if not stage:return payload
        if len(pics)>1:obs=see37(pics,eng.net)
    else:obs=see37(pics,eng.net)
    g=model37(stage)
    pose=fit38(g,pics,obs)
    pred=results38(g,pics,obs['combined'],pose,eng)
    if eng.primary=='previous':pose=original38(pose)
    report=dict(all=pred[eng.primary+'+'+args.scope],instances=pred['instances'])
    payload['scope']=args.scope
    payload['scope_text']='현재 단계에서 추가된 부품만 검사합니다. 이전 단계 오류는 전체 검사를 선택해 주세요.' if args.scope=='last'else '이 단계의 조립체 전체에서 의심되는 한 곳을 찾습니다.'
    cut=eng.cuts[eng.primary]['ordinary']
    first=assess41(stage,info[0],report,pose,cut,0,args.part)
    payload['inspection']=first
    payload['coordinates']='정방향 사진의 왼쪽 위가 (0,0), 오른쪽 아래가 (1,1)입니다. 표시는 추정 위치입니다.'
    uid=args.part or first['suggested']
    source=first
    if args.angle or args.angle_sample is not None:
        second=assess41(stage,info[1],report,pose,cut,1,uid)
        if first['suggested']and second['suggested']:
            agreement='SAME_SITE_REVIEW'if first['suggested']==second['suggested']else 'DISAGREE'
        else:
            agreement='ONE_VIEW_ONLY'if first['suggested']or second['suggested']else 'UNRESOLVED'
        if uid is None and second['suggested']:
            uid=second['suggested'];source=second
        payload['second_view']=dict(inspection=second,result=agreement,
            text='수정 전 두 방향의 추정을 비교했습니다. 같은 지점을 가리켜도 오류 확정은 아닙니다.',automatic=False)
    if args.recheck or args.again_sample is not None:
        j=len(pics)-1
        after=assess41(stage,info[j],report,pose,cut,j,uid)
        payload['recheck']=dict(inspection=after,result=after41(source,after),
            text='같은 부품 자리에 대한 신호만 비교했습니다. 보이지 않는 곳과 조립 전체는 직접 확인해 주세요.',automatic=False)
    return payload
def cli41(argv):
    if not argv or '--help'in argv or '-h'in argv:parser41().print_help();return 0
    try:
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            args=parser41().parse_args(argv)
            result=execute41(args)
            body=json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)
    except Bad41 as e:print(str(e));return 2
    except Exception:print('로컬 모형·가중치와 CUDA 환경을 확인해 주세요. 판정을 완료하지 못했습니다.');return 3
    print(body);return 0
if __name__=='__main__':raise SystemExit(cli41(sys.argv[1:]))
