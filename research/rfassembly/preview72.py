"""Opt-in local 31146 preview. No paths, server-side photo cache or arbitrary product inputs."""
from pathlib import Path
from functools import lru_cache
import json,sys
import numpy as np
from inspect47 import Bad41,read47,analyze47
from session47 import entry47
BASE=Path(__file__).resolve().parent
@lru_cache(1)
def policy72():
    from candidates69 import rd,PATH,filehash,rules
    policy=rd(PATH/'selection.json')
    assert policy['plan']==filehash(PATH/'plan.json') and rd(PATH/'plan.json')==rules()
    return policy['winner']
def rank72(e,img):
    from fast69 import fastsearch
    r=fastsearch(e,img[None])[0][0]
    return dict(stages=r['rank'][:3],status='SUGGEST' if r['accept'] else 'CHOOSE_MANUALLY')
def locate(e,raw,item='auto'):
    from candidates69 import initialize37,frame54,cases69,maps,compute69,choose69
    initialize37()
    full,meta=read47(raw)
    candidates=cases69(frame54(raw),meta,maps(e,full[None])[0])
    options=compute69(e,[candidates])[0]
    chosen=choose69(options,policy72())
    # Always require manual agreement before changing the photo used for inspection.
    boxes=[dict(box=o['box'],roi=o['roi']) for o in options]
    if item=='all':idx=-1
    elif item=='auto':idx=chosen['idx'] if chosen['status']=='FOCUS' else -1
    elif item in ('0','1','2','3','4') and int(item)<len(boxes):idx=int(item)
    else:raise Bad41('대상 영역을 다시 골라 주세요.')
    original=item=='auto'and chosen['status'] in ('NO_TARGET','MULTIPLE','UNCERTAIN')
    result=dict(automatic=False,state=chosen['status'],boxes=boxes,selected=idx,stages=[],status='CHOOSE_MANUALLY')
    if not original:
        # Isolated pixels are useful for retrieval only. They must never reach a defect comparison.
        result.update(rank72(e,candidates[idx].crop if idx>=0 else full))
    return result
def identify(e,raw,x,y):
    from click68 import predict68
    return predict68(e,raw,x,y)
def unpack_album(raw):
    from tools79 import unpack_album as parse
    return parse(raw)
def inspect(e,files,stage,scope,search,part,*,task='parts'):
    if task=='join':
        from tools79 import joined
        return joined(e,files,stage,scope)
    if task=='references':
        from tools79 import comparison
        return comparison(e,files,stage,scope)
    if task!='parts':raise Bad41('검사 방식을 확인해 주세요.')
    # The cheap atlas proposes stages before inspection. Always retain the original full sweep when the user requests a cross-check.
    from parts79 import stable_parts
    return stable_parts(e,files,stage,scope,search,part)
def page(raw):
    page=raw.decode('utf8')
    def add(before,after):
        nonlocal page
        assert page.count(before)==1,before
        page=page.replace(before,after)
    ui=(BASE/'panel72.html').read_text('utf8')
    html,js=ui.split('<!-- CODE -->')
    add('<div aria-live="polite" id="feedback47"',html+'<div aria-live="polite" id="feedback47"')
    add('사진에서 부품 찾기 · 실험','부품을 눌러 번호 찾기')
    add('사진과 비슷한 단계도 찾기 · 시간이 더 걸려요','검사할 때 첫 사진의 단계 정밀 검색 · 시간이 걸려요')
    add('  text(\'which47\',labels[j]);',"  text('which47',labels[j]+(f.original?' · 선택한 영역':''));")
    add(" $('run47').disabled=busy", " refresh72();\n $('run47').disabled=busy")

    add('function scopeText(){',js+'\nfunction scopeText(){')

    add(" if(!enabled||busy||pending54||decoding||!files[0])return;", """ if(!enabled||busy||pending54||decoding||!files[0])return;
 const snapshot72=sequence;
 let repeat72;
 try{repeat72=await duplicate72()}catch(_){if(sequence===snapshot72)say('사진을 확인할 수 없어요. 이 PC에서 다시 열어 주세요.',true);return}
 if(sequence!==snapshot72)return;
 if(repeat72){say('같은 사진이 있어요. 다른 각도나 수정 후 새로 찍은 사진을 사용하세요.',true);return}
 if(!enabled||busy||pending54||decoding||!files[0])return;""")
    from ui79 import include79
    from angles80 import enrich
    return enrich(include79(page)).encode('utf8')
if __name__=='__main__':raise SystemExit(entry47(sys.modules[__name__]))
