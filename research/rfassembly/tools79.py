"""Optional local modes. Coordinates in responses always refer to original submitted frame, never a synthetic comparison."""
from source67 import *
from inspect47 import validate47,Bad41,frames47,read47
import struct
from functools import lru_cache
from PIL import Image

@lru_cache(1)
def link_table():
    return rd(P/'v71/alignment/recipe.json')['links']
def joined(e,files,stage,scope):
    from decision71 import decide
    from support71 import model37,links71,alignment,extract,lift49,initialize37
    from map55 import reference55
    from target41 import orient41
    info=validate47(stage,scope,False,None)
    if stage not in link_table():raise Bad41('이 단계는 부품별 검사로 확인해 주세요.')
    initialize37()
    assert link_table()==links71()
    lookup,ims,metas=frames47(files)
    prev=link_table()[stage]
    b,g=model37(prev),model37(stage)
    # Each upload is evaluated in a fixed one-photo batch. Adding a new angle or a later
    # photo must not change the first frame's pose, eligibility or score.
    triples=[alignment(e,b,g,im[None])for im in ims]
    def stack(i):
        return {key:np.concatenate([trip[i][key]for trip in triples],0)for key in triples[0][i]}
    obs,l,r=stack(0),stack(1),stack(2)
    dataset=extract(b,g,ims,obs,l,r)
    status,values=decide(dataset)
    moved,valid=lift49(g,b,l)
    result=dict(target=stage,scope=scope,mode='join',model='71-'+rd(P/'v71/decision/selected.json')['name'],
        prior=prev,added=len(info['focus']),automatic=False)
    for k,j in lookup.items():
        state=str(status[j]);absent=state=='PARENT'
        cam=moved if absent else r
        if absent:
            coverage=float(dataset['visible'][j]);ok=bool(valid[j])
        else:
            coverage=float(dataset['visible_goal'][j]);ok=state=='ASSEMBLED_SHAPE'
        # Clipped projects must not promise a precise place on the photograph.
        ref=reference55(g,cam,j,metas[j])if ok and coverage>=.95 else dict(available=False,automatic=False)
        angle=orient41(stage,g.added,tuple(cam[key][j,0]for key in ('rot','t','focal'))if ok else None)
        result[k]=dict(status=state,view=int(angle),reference=ref,in_frame=bool(coverage>=.95),automatic=False)
    if 'angle'in result:
        a,c=result['first']['status'],result['angle']['status']
        result['conflict']=bool(a!=c and 'UNCERTAIN'not in (a,c))
        if result['conflict']:
            for k in ('first','angle'):result[k]['reference']=dict(available=False,automatic=False)
    if 'again'in result:
        after=result['again']['status'];prev_state=result['first']['status']
        if result.get('conflict')or prev_state!='PARENT':check='NOT_VERIFIED'
        elif after=='ASSEMBLED_SHAPE' and result['again']['in_frame']:check='CHANGED'
        elif after=='PARENT':check='UNCHANGED'
        else:check='NOT_VERIFIED'
        result['comparison']=check
    return result
def unpack_album(raw):
    # Little endian: count, lengths for three query slots, then length for each reference, then pixels.
    fail='같은 단계의 서로 다른 정상 사진 32~48장과 검사 사진을 확인해 주세요.'
    if len(raw)<16:raise Bad41(fail)
    n=struct.unpack_from('<I',raw)[0]
    if not 32<=n<=48 or len(raw)<(4+n)*4:raise Bad41(fail)
    sizes=struct.unpack_from('<'+'I'*(n+3),raw,4);at=(4+n)*4
    if not sizes[0]or not all(sizes[3:])or max(sizes)>520000 or sum(sizes)+at!=len(raw):raise Bad41(fail)
    pieces=[]
    for size in sizes:
        v=raw[at:at+size];at+=size
        if size:
            try:
                with Image.open(io.BytesIO(v),formats=['JPEG','PNG'])as pic:
                    if max(pic.size)>384 or min(pic.size)<64:raise Bad41(fail)
            except Exception:raise Bad41(fail)from None
        pieces.append(v)
    return {k:v for k,v in zip(('first','angle','again'),pieces[:3])if v},pieces[3:]
@lru_cache(1)
def ready79():
    from manual75 import restore74
    from compatible78 import C,rule
    saved=rd(C/'gate.json')
    assert filehash(C/'recipe.json')==saved['source']and rd(C/'recipe.json')==rule()
    return (*restore74(),saved['cut'])
def comparison(e,package,stage,scope):
    from manual75 import codes75,construct75,ensemble75,initialize37
    initialize37();imgs,album=package
    mapping,queries,metas=frames47(imgs)
    normals=[read47(raw)[0] for raw in album]
    pool=np.stack(normals)
    used=set()
    for canvas in [*queries,*normals]:
        z=sha(canvas.tobytes())
        if z in used:raise Bad41('중복된 사진이 있습니다. 비교할 정상 사진과 검사 사진은 모두 달라야 합니다.')
        used.add(z)
    networks,norm,cut,compat=ready79()
    # Keep descriptor inference at the same block size as offline measurement. Padding is
    # removed before retrieval, so repeated photos never enter the reference bank.
    def stable_code(shots):
        pad=(-len(shots))%8
        full=np.concatenate([shots,np.repeat(shots[-1:],pad,axis=0)])if pad else shots
        return {k:a[:len(shots)]for k,a in codes75(e.vision,full).items()}
    clean=stable_code(pool);probe=stable_code(queries)
    aligned=construct75(clean,probe)
    pieces=[ensemble75(networks,norm,aligned['pair'][j:j+1],aligned['transform'][j:j+1]) for j in range(len(queries))]
    out={k:np.concatenate([p[k]for p in pieces])for k in pieces[0]}
    result=dict(mode='references',target=stage,scope=scope,model='74-reference',automatic=False,count=len(album))
    for key,j in mapping.items():
        meta=metas[j];a,b=meta['offset'];w,h=meta['dimensions']
        pos=[(float(out['x'][j])+.5-a)/w,(float(out['y'][j])+.5-b)/h]
        ok=bool(aligned['score'][j,0]>=compat)
        alert=bool(out['confidence'][j]>=cut)
        valid=bool(out['valid'][j] and all(0.<=v<1. for v in pos))
        status='RETAKE'if not ok or alert and not valid else ('PHOTO_SIGNAL'if alert else'NO_ALERT')
        result[key]=dict(status=status,point=pos if status=='PHOTO_SIGNAL'else None,automatic=False)
    if 'again'in result:
        before=result['first']['status'];after=result['again']['status']
        if before=='PHOTO_SIGNAL'and after=='NO_ALERT':result['comparison']='CHANGE_ONLY'
        elif after=='PHOTO_SIGNAL':result['comparison']='STILL_SIGNS'
        else:result['comparison']='NOT_VERIFIED'
    return result
