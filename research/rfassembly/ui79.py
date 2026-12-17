"""Install optional, separate review workflows into the opt-in page only."""
from tools79 import A,link_table,json,P,rd
from source67 import src,sha
import base64
def include79(page):
    template=A/'panel79.html'
    motion=rd(P/'v79/motion/sweep.json')
    assert motion['code']==src('motion79','route23','contacts23','assembly23')
    exploded={k:v['offset'] for k,v in motion['paths'].items() if v['illustrate'] and not v['blocked']}
    html,script=template.read_text('utf8').split('<!-- SCRIPT -->')
    # Only two pre-registered public photos of the build, never a folder glob or user path.
    bank=[];public=rd(P/'v76/protocol.json')['inputs']
    for key in ('p14','p19'):
        f=P/'v66/rgb'/(key+'.png')
        if f.resolve()!=f or not f.is_file():
            bank=[];break
        data=f.read_bytes()
        if sha(data)!=public[key]:
            bank=[];break
        bank.append(base64.b64encode(data).decode('ascii'))
    script=script.replace('/*DEMO*/null',json.dumps(bank))
    def replace(a,b):
        nonlocal page
        if page.count(a)!=1:raise RuntimeError('Review layout is not compatible with the current shell.')
        page=page.replace(a,b)
    script=script.replace('/*LINKS*/null',json.dumps(link_table(),separators=(',',':')))
    replace('<div id="choices47">',html+'<div id="choices47">')
    replace('function scopeText(){',script+'\nfunction scopeText(){')
    replace("  change(first);paint=pending;setHash();","""  change(first);
  const v79="""+json.dumps(exploded,separators=(',',':'))+"""[stage];
  if(!clip&&v79){clip=[lesson.focus.slice(),v79];clip.illustration=true}
  paint=pending;setHash();""")
    replace("  text('show3d47',clip?'3D 결합 동작 보기':'3D 결합 위치 보기');","  text('show3d47',clip?.illustration?'3D 결합 전후 보기':clip?'3D 결합 동작 보기':'3D 결합 위치 보기');")
    replace(" text('motion',note);request()", """ if(clip?.illustration&&!solo)note='묶음의 위치를 보여 주는 참고 동작입니다. 실제 체결 방법은 설명서에서 확인하세요.';
 text('motion',note);request()""")
    replace(" $('change47').disabled=decoding;"," $('change47').disabled=decoding;refresh79();")
    replace(' if(clear){files.fill(null);selected=0}'," if(clear){files.fill(null);selected=0;clear79()}")
    replace(" const suspect=r.suggested;", """ $('view47').hidden=report.mode==='references';
 if(report.mode){display79(r);return}
 const suspect=r.suggested;""")
    replace(" if(!enabled||busy||pending54||decoding||!files[0])return;\n invalidate();busy=true;toggle();",""" if(!enabled||busy||pending54||decoding||!files[0])return;
 if(mode79.value!=='parts')return run79();
 invalidate();busy=true;toggle();""")
    replace(" render(selected);\n document.querySelector('.paper').scrollIntoView",""" render(selected);
 if((report?.mode==='join'||r.suggested)&&clip&&!running&&gl)play();
 document.querySelector('.paper').scrollIntoView""")
    # All controls and picking must use the same set of parts as the visible highlight.
    replace("function change(id,keepAngle=false){","""function change(id,keepAngle=false){
 delete document.body.dataset.assembly;""")
    replace("  if(solo&&k!==uid)continue;","""  const selected79=document.body.dataset.assembly?lesson.focus.includes(k):k===uid;
  if(solo&&!selected79)continue;""")
    replace('active=(k===uid);','active=selected79;')
    replace("  if(pending)document.body.dataset.assembly='1';","""  document.body.dataset.assembly=pending?'1':'2';
  if(clip&&lesson.focus.some(k=>!clip[0].includes(k)))clip=null;""")
    replace("  controls();\n  if(report.conflict)","""  controls();
  const group79={'helicopter-33':'헬리콥터','truck-63':'트레일러','helicopter-30':'착륙 장치'}[stage]||'이번 단계 조립체';
  $('thumb').src=lesson.preview;
  $('when').hidden=true;
  text('partTitle',group79+' · 부품 '+report.added+'개');
  text('partNote','설명서 '+lesson.pages.join(', ')+'쪽 · 개별 번호는 3D에서 부품을 누르세요.');
  if(report.conflict)""")
    replace(" text('motion',note);request()", """ if(document.body.dataset.assembly&&gl){
  if(solo)note='이번 단계에서 추가하는 묶음입니다. 개별 번호는 부품을 눌러 확인하세요.';
  else if(!clip)note='이번 단계에서 조립한 위치입니다. 끼우는 방향은 설명서를 확인하세요.';
  else if(!clip.illustration)note='이번 단계에 추가하는 묶음의 결합 방향입니다.';
 }
 text('motion',note);request()""")
    replace(" selected=j;\n const f=files[j];"," selected=j;\n delete document.body.dataset.assembly;\n const f=files[j];")
    replace(" if(enabled){paint=false;controls()}",""" if(document.body.dataset.assembly)change(uid,true);
 if(enabled){stop();if(clip?.illustration)clip=null;paint=false;controls()}""")
    return page
