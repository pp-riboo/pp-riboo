"""Offer a second angle after an inconclusive single photo. Only example pixels are embedded."""
from source67 import *
import base64

def sequence80():
    h=P/'v80/31146'
    files=[h/'target/truck-14.npz',h/'rephoto/targets/truck-14-first.npz',h/'rephoto/targets/truck-14-again.npz']
    if not all(f.resolve()==f and f.is_file()for f in files):return []
    data=[]
    for j,f in enumerate(files):
        with np.load(f,allow_pickle=False)as q:
            x=q['images'][0] if j==0 else q['image']
        assert x.shape==(384,384,3)and x.dtype==np.uint8
        ok,b=cv2.imencode('.png',x[:,:,::-1]);assert ok
        data.append(base64.b64encode(b).decode('ascii'))
    return data
def enrich(page):
    script=(A/'angles80.js').read_text('utf8').replace('/*ANGLED*/null',json.dumps(sequence80()))
    def swap(a,b):
        nonlocal page
        assert page.count(a)==1,a
        page=page.replace(a,b)
    swap('<button id="render79">합성 검사 실행</button></div>',"""<button id="render79">합성 검사 실행</button></div>
 <button id="try80" hidden style="width:100%;min-height:42px;margin-top:8px">트럭 14단계 · 다른 각도로 다시 찾기</button>""")
    swap('<p id="origin79"',"""<button id="next80" hidden style="background:#164db0;color:white;font-weight:700;padding:10px"></button>
<p id="origin79" """.rstrip())
    swap('function scopeText(){',script+'\nfunction scopeText(){')
    swap('refresh79();','refresh79();refresh80();')
    swap(" if(report.views)line(guesses[report.views]);",""" if(report.views)line(guesses[report.views]);
 if(!report.angle&&!report.again&&!r.suggested&&j===0){
  line('가려진 부분은 놓칠 수 있어요. 추천 각도를 확인한 뒤 조립을 바꾸지 말고 다른 각도에 사진을 추가하세요.',true);
  text('view47','추천 촬영 각도 보기');
 }else text('view47','다음 촬영 각도');""")
    swap(" $('view47').hidden=report.mode==='references';",""" $('view47').hidden=report.mode==='references';
 text('view47','다음 촬영 각도');""")
    return page
