"""Generate audit targets only after every model has sealed its RGB-only forecasts. No model result is read by the annotator."""
from paired26 import *
from fresh24 import OUT24,FRESH24,verify_received24
SCOREPATH27=P/'v27'
GOAL27=SCOREPATH27/'labels'
def heldfile27(n,k,kind):
    assert n in manifest24()['names']['audit'] and k in manifest24()['names']['audit'][n]
    name=OUT24/n/kind/(k+('.png'if kind in ('image','mask')else'.txt'))
    assert name.is_relative_to(OUT24)and name.resolve()==name
    assert sha09(name)==read09(FRESH24)['files'][name.relative_to(OUT24).as_posix()]
    return name
def true_pose27(n,k):
    e=np.loadtxt(heldfile27(n,k,'pose'))
    K=np.loadtxt(heldfile27(n,k,'intrinsic'))
    e[:3,3]*=1000.
    assert np.isfinite(e).all()and np.isfinite(K).all()and np.linalg.norm(e[:3,:3].T@e[:3,:3]-np.eye(3))<.001
    return e,K
def observed27(g,k):
    def load(kind):
        file=heldfile27(g.n,k,kind)
        return cv2.imdecode(np.frombuffer(file.read_bytes(),'u1'),cv2.IMREAD_UNCHANGED)
    e,K=true_pose27(g.n,k)
    face=projection24(g,e,K)
    outer=load('mask')>0
    rgb=load('image')[:,:,::-1].copy()
    assert face.shape==outer.shape==rgb.shape[:2]==(576,768)
    sam=face>=0
    return NS(im=rgb,mask=np.where(sam&outer,g.ids[face],0).astype('u1'),full=outer,
          agreement=float((sam&outer).sum()/max(1,(sam|outer).sum())))
def pose_observe27(n,q,k):
    e,K=true_pose27(n,k)
    u,b=position26(n)[q['origin']]
    return mobile_angle26(q,u,b,grid24(q['origin']),e,K)
def geometry_labels27(z,n,j):
    assert z=='audit'
    group=full24(z)[n];q=group['views'][j]
    ids=read24(z,n,q,'id')
    # Areas come from the same projected-surface rules as development; no filtering in evaluation.
    rng=np.random.default_rng(SEED26)
    for item in q['labels']:
        if item['shape']is None:continue
        ordered=item['i'];r=group['rows'][ordered-1]
        piece=ids==ordered
        assert int(piece.sum())==item['area']and r['usable']=='geometry'
        projection=portrait26(pose_observe27(n,r,q['key']),rng)
        ratio,fit,area=compare26(piece,projection)
        yield dict(photo=j,slot=ordered,symbol=norm26(item['shape']),visible=item['area'],box=item['box'],
                  full=area,observed_fraction=ratio,proportional_fit=fit)
def labels_locked27():
    p=SCOREPATH27/'forecasts.json'
    d=read09(p)
    assert d['decision']==sha09(SCOREPATH27/'choice.json')and len(d['forecasts'])==4
    for version,h in d['forecasts'].items():
        assert h==sha09(SCOREPATH27/'audit'/version/'forecast.json')
    return sha09(p)
def build_labels27():
    lock=labels_locked27()
    from auditlabels27 import linked_audit27
    verify_received24()
    plan=dict(forecasts=lock,geometry=codes24('auditlabels27 auditview27 paired26 grid24 faces24 views24 surface24 atlas24'),
                 notice='This harness reads public calibration and provided meshes solely to score forecasts. No inferred part numbers or photos are imported by the labeling sheet. Surrogate shape IDs only, partly labeled; no negative labeling of unassigned areas.')
    frozen_file(GOAL27/'decision.json',plan)
    build_set24('audit',make_geo=linked_audit27,newview=observed27)
    groups={};counts=Counter()
    for n,v in full24('audit').items():
        stats=[]
        for j in range(len(v['views'])):stats.extend(geometry_labels27('audit',n,j))
        groups[n]=len(stats)
        for row in stats:
            counts.update(total=1,under40=int(row['observed_fraction']<.4),small=int(row['visible']<350),
                in_library=int(row['symbol']in list26('common')),trained=int(row['symbol']in list26('train')))
        f=GOAL27/(n+'.json')
        frozen_file(f,dict(inputs=sha09(GOAL27/'decision.json'),labels=stats))
    assert counts['total']==read09(MAP24/'audit.json')['shape_count']
    files={n:sha09(GOAL27/(n+'.json'))for n in groups}
    frozen_file(GOAL27/'complete.json',dict(settings=sha09(GOAL27/'decision.json'),marks=sha09(MAP24/'audit.json'),
                   files=files,observations=groups,counts=dict(counts)))
    print('labels prepared after forecast seal',counts,flush=True)
if __name__=='__main__':build_labels27()
