"""User-pointed *visible* part lookup, never an omission or approval decision.
Every picture uses the same full manual inventory. No step or filename enters inference.
"""
from source10 import P,A,sha09,read09,frozen_file,np,cv2
from atlas24 import codes24
from score27 import norm26,list26,gallery27,features27
from camera27 import detect27,cut27,slices27
from fit43 import SEED43,seed25,torch,DECISION43,reload43
from collections import defaultdict
from functools import lru_cache
from types import SimpleNamespace as NS
from safetensors.torch import load_file,save_file
from PIL import Image,ImageOps
import io,sys,math
from inspect47 import Bad41,MAX_BYTES,read47
from time import perf_counter
H54=P/'v54'
PROTOCOL54=H54/'inventory.json'
REF54=H54/'reference.safetensors'
CHECK54=H54/'reference.json'
BOOK54=P/'v41'/'index.json'
PLAN54=dict(task='User asks what visible part covers a point. Use the actual RGB, predicted mask and shape descriptors against all manufacturer numbers in a registered assembly, never the intended step or its correct part. Absence, color, duplicate installation and automatic approval are not inferred. No photograph retention.',
    candidate='Only independently supported 31146 LDraw geometries. Exclude proxy and tracker records. Resolve design aliases using frozen 26. Compare top three normalized projected features. Never substitute an expected slot for an absent mask or fabricate confidence.',
    forms='Existing 26 joint backbone. Use exactly the same frozen 286 reference embeddings as the main detector. Study 31146 as a full inventory subset with a newly computed reference centroid. One bank of 96 standard LDraw views per design. No extra gradient update or training on 31146.',
    point='Choose the highest scoring RF instance whose foreground contains the point, fixed .35 detection setting with 48 proposals, per prior 27. No nearest-box fallback. Offer shape suggestions, no correction or confirmation. Do not map an uncertain part directly to a unique position.',
    automatic=False)
def specs54():
    status=read09(DECISION43)
    assert status['chosen']=='joint'
    pieces=read09(BOOK54)['pieces']
    available=defaultdict(set);out=[]
    for uid,p in pieces.items():
        if p['source']!='ldraw':
            out.append(uid);continue
        allowed=str(p['design'])
        available[norm26(allowed)].add(allowed)
    designs={k:sorted(v)for k,v in sorted(available.items())}
    labels=list(list26('common'));assert len(set(labels))==len(labels)==286
    include=[j for j,k in enumerate(labels)if k in designs]
    assert len(include)==len(designs)==87 and len(out)==6 and len(pieces)==270
    return dict(model=status['arms']['joint']['weights'],origin=sha09(DECISION43),book=sha09(BOOK54),settings=PLAN54,keys=labels,subset=include,
       code=codes24('find54 match20 score27 camera27 predict27 scores26 fit43 measure43'),all=designs,excluded=sorted(out),automatic=False)
def setup54():
    seed25(SEED43);cv2.setNumThreads(1);torch.set_num_threads(2)
@torch.inference_mode()
def compile54():
    tic=perf_counter()
    setup54();plan=specs54()
    frozen_file(PROTOCOL54,plan)
    w,h=reload43('joint',0);w.net.eval();h.eval()
    data=gallery27(w,h,plan['keys'])['value'].contiguous().cpu()
    assert tuple(data.shape[:2])==(286,96)and torch.isfinite(data).all()
    assert REF54.resolve()==REF54
    if not REF54.is_file():save_file({'embedding':data},str(REF54))
    check=load_file(str(REF54),device='cpu')
    assert list(check)==['embedding']and torch.equal(check['embedding'],data)
    frozen_file(CHECK54,dict(algorithm=sha09(PROTOCOL54),digest=sha09(REF54),shape=list(data.shape)))
    print('manual catalog',len(plan['subset']),'of',len(plan['keys']),len(plan['excluded']),'unconfirmed slots',int(perf_counter()-tic),'s')
@lru_cache(1)
def catalog54():
    info=read09(CHECK54);plan=read09(PROTOCOL54)
    assert info['digest']==sha09(REF54)and info['algorithm']==sha09(PROTOCOL54)and plan==specs54()
    bank=load_file(str(REF54),device='cpu')['embedding']
    assert list(bank.shape)==info['shape']
    subset=torch.tensor(plan['subset'],dtype=torch.long)
    return NS(plan=plan,common=bank,manual=bank.index_select(0,subset),keys=[plan['keys'][i]for i in plan['subset']])
@torch.inference_mode()
def order54(w,h,crops,compare=False):
    from match20 import independent_scores20
    bank=catalog54();ans=[[],[]]if compare else [[]]
    if len(crops):
        for j in range(0,len(crops),600):
            encoded=features27(w,h,crops[j:j+600],'raw')['value']
            for i,records in enumerate([bank.manual,bank.common]if compare else[bank.manual]):
                scores=independent_scores20(records,encoded).numpy()
                assert np.isfinite(scores).all()and len(scores)==len(encoded)
                ans[i].append(np.argsort(-scores,axis=1,kind='stable')[:,:3].astype('i2'))
    return [np.vstack(a)if a else np.zeros((0,3),'i2')for a in ans]
def hit54(q,column,row):
    for i,(box,mask)in enumerate(zip(q.boxes,q.masks,strict=True)):
        sy,sx=slices27(box)
        v,u=row-sy.start,column-sx.start
        if 0<=v<mask.shape[0]and 0<=u<mask.shape[1]and mask[v,u]:return i
    return None
def frame54(raw):
    # Same MIME and sanity restrictions as scene inspection. Decode a larger frame for individual parts.
    read47(raw)
    with io.BytesIO(raw)as b,Image.open(b,formats=['PNG','JPEG'])as im,ImageOps.exif_transpose(im)as pic:
        rgb=np.asarray(pic.convert('RGB'),dtype=np.uint8)
    size=max(rgb.shape[:2])
    if size>1152:rgb=cv2.resize(rgb,None,fx=1152/size,fy=1152/size,interpolation=cv2.INTER_AREA)
    return rgb
def point54(x,y):
    if not all(isinstance(z,(int,float))and not isinstance(z,bool)and math.isfinite(z)and 0<=z<1 for z in(x,y)):
        raise Bad41('사진 안의 부품 한가운데를 선택해 주세요.')
@torch.inference_mode()
def lookup54(engine,raw,x,y):
    point54(x,y)
    rgb=frame54(raw);height,width=rgb.shape[:2]
    bank=catalog54();w=engine.vision.backbone;h=engine.vision.identity
    q=cut27(detect27(w.net,[rgb])[0]['center'])
    col,row=int(x*width),int(y*height)
    pos=hit54(q,col,row)
    fields=dict(automatic=False,product='31146',source='photo_shape',classes=len(bank.keys))
    if pos is None:
        return dict(**fields,status='NO_MASK',suggestions=[],outline=[],notice='이 지점의 부품 윤곽을 찾지 못했어요. 더 가까이 찍거나 부품 가운데를 눌러 주세요.')
    pred=order54(w,h,q.crops[pos:pos+1])[0][0]
    suggestions=[bank.plan['all'][bank.keys[i]]for i in pred]
    sy,sx=slices27(q.boxes[pos])
    contours,_=cv2.findContours(q.masks[pos].astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    chosen=[c for c in contours if cv2.pointPolygonTest(c,(col-sx.start,row-sy.start),False)>=0]
    outline=[]
    if chosen:
        c=cv2.approxPolyDP(max(chosen,key=cv2.contourArea),.6,True)
        if len(c)>=3 and len(c)<=512:
            outline=[[round((float(a)+sx.start+.5)/width,6),round((float(b)+sy.start+.5)/height,6)]for a,b in c[:,0]]
    return dict(**fields,status='CANDIDATES',suggestions=suggestions,outline=outline,
           notice='제품의 부품 목록에서 모양이 비슷한 순서예요. 색상과 설치 자리는 설명서에서 직접 확인하세요.')
if __name__=='__main__':compile54()
