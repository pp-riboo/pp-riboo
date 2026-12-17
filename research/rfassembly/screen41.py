"""Run the generated guide alone with a temporary, offline browser profile below this experiment."""
from manual41 import *
import os, subprocess, tempfile
import sys
BASE=OUTPUT/'checks'
ENGINE=Path('TOOLS/Browser')
PROBE=r"""
<script>
(function(){
 const ok=(x,name)=>{if(!x)throw Error(name)};
 let summary={};
 try{
  ok(stage==='truck-40'&&uid==='T113','route');ok(gl&&gl.getParameter(gl.DEPTH_BITS)>0,'webgl');
  draw();ok(drawn&&gl.getError()===gl.NO_ERROR,'first');
  const scan=()=>{
   draw();let pixels=new Uint8Array(scene.width*scene.height*4),visible=0,hot=0,hash=0;
   gl.readPixels(0,0,scene.width,scene.height,gl.RGBA,gl.UNSIGNED_BYTE,pixels);
   for(let i=0;i<pixels.length;i+=4)if(pixels[i+3]){
     visible++;hash=(Math.imul(hash,31)+i+pixels[i]*3+pixels[i+1]*7+pixels[i+2]*11)>>>0;
     if(pixels[i]>163&&pixels[i+1]<141&&pixels[i+2]<74&&pixels[i]>pixels[i+1]*1.5)hot++;
   }
   return {visible,hot,hash};
  };
  let original=scan();summary.pixels=original;
  ok(original.visible>3000&&original.hot>40,'marker');
  const width=window.innerWidth;
  ok(document.documentElement.scrollWidth<=document.documentElement.clientWidth+1,'width');
  $('play').click();ok(running,'go');$('play').click();ok(!running,'pause');
  $('seek').value='300';$('seek').dispatchEvent(new Event('input'));ok(time===300,'scrub');
  let moved=scan();summary.moved=moved;
  ok(moved.hash!==original.hash&&moved.hot>20,'animated');
  $('isolate').click();ok(solo&&$('playbar').hidden,'isolate');
  let block=scan();ok(block.visible>1200,'mesh');$('isolate').click();$('center').click();ok(closeup,'focus');
  $('paint').click();ok(!paint,'real colors');
  $('more').click();ok(zoom>1,'zoom');$('less').click();$('reset').click();ok(zoom===1&&!closeup,'reset');
  scene.dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowLeft'}));ok(yaw!==D.angles[baseAngle][0],'rotate');$('sideAngle').click();ok(baseAngle===lesson.second,'next camera');
  $('startAngle').click();ok(baseAngle===lesson.first,'default camera');
  $('search').value='63864';$('search').dispatchEvent(new Event('input'));
  ok($('parts').querySelector('[data-uid="T114"]'),'lookup');
  $('parts').querySelector('[data-uid="T114"]').click();ok(uid==='T114','copy');
  $('search').value='H033';$('search').dispatchEvent(new Event('input'));
  $('parts').firstChild.click();ok(stage==='helicopter-15'&&uid==='H033','cross section');
  $('demo').click();ok(trial&&caseKey==='flight','example');
  for(const k of Object.keys(D.examples)){
    $('eg-'+k).click();ok(caseKey===k&&trial.stage===stage&&uid===trial.uid,'case '+k);
    ok($('pin').hidden===!trial.point,'point');$('after').click();ok($('pin').hidden,'no point');
    $('before').click();ok($('photo').src===trial.images[0],'before');
    ok(document.documentElement.scrollWidth<=document.documentElement.clientWidth+1,'example overflow');
  }
  $('manual').click();ok(!trial,'guide');
  let m=0,seen=0,linked=0,fail=[];
  for(const key of keys){
    openStage(key);ok(key===stage&&lesson.nodes[uid],key);
    if(document.documentElement.scrollWidth>document.documentElement.clientWidth+1)fail.push(key);
    m+=lesson.m.length;seen+=lesson.focus.length;linked+=Object.keys(lesson.nodes).length;
    if(['truck-01','truck-11','truck-40','truck-60','helicopter-15','helicopter-33'].includes(key)){
      let a=scan();ok(a.visible>1000,'stage '+stage);summary[key]=a;
    }
  }
  summary.overflow=fail;summary.w=width;ok(!fail.length,'step overflow');
  summary.paths=m;summary.slots=linked;summary.learn=seen;
  ok(m===146&&linked===3415&&$('next').disabled,'coverage');
  $('allParts').click();ok($('parts').children.length===270,'combined');
  $('prev').click();ok(stage==='helicopter-32','back');
  openStage('truck-01');ok($('prev').disabled,'first');
  openStage('truck-63');$('next').click();ok(stage==='helicopter-01','next');
  ok(gl.getError()===gl.NO_ERROR,'GPU');
  fallback();openStage('truck-40');ok($('playbar').hidden&&!$('preview').hidden&&!$('message').hidden,'fallback');
  summary.status='verified';
 }catch(e){summary.error=String(e.message);summary.where=String(e.stack).split('\n').slice(0,3).map(x=>x.split(':').slice(-2).join(':'))}
 const result=document.createElement('output');result.id='checks';result.textContent=JSON.stringify(summary);
 document.body.replaceChildren(result);
 if(parent!==window)parent.postMessage(result.textContent,'*');
})();
</script>"""
def probe(mode):
    assert mode in ['desktop','phone','example','missed','end','test','small']
    assert ENGINE.is_file() and BASE.resolve()==BASE and OUTPUT.resolve()==OUTPUT
    BASE.mkdir(exist_ok=True)
    private=tempfile.TemporaryDirectory(dir=BASE,ignore_cleanup_errors=True)
    with private as tempdir:
        temp=Path(tempdir)
        p=RESULT
        test=mode in ['test','small']
        if test:
            content=RESULT.read_text('utf8')
            assert content.startswith(IDENTIFIER)
            p=temp/'probe.html'
            p.write_text(content.replace('</body>',PROBE+'</body>'),encoding='utf8')
        view={'small':'375,820','desktop':'1390,995','phone':'397,960','example':'1340,950','missed':'397,1000','end':'1370,960'}.get(mode,'1090,910')
        target={'example':'#example/truck','missed':'#example/missed','end':'#helicopter-33/H033'}.get(mode,'')
        # Desktop Chromium has a minimum 500 CSS-pixel window. Give the test page its own viewport.
        if mode in ('phone','small','missed'):
            width,height=view.split(',')
            source=p.as_uri()+target
            p=temp/'viewport.html'
            target=''
            p.write_text('<!DOCTYPE html><meta charset="utf-8"><style>body{margin:0;overflow:hidden}iframe{display:block;border:0}</style>'
               '<script>onmessage=e=>{if(e.source===document.querySelector("iframe")?.contentWindow){'
               'const value=document.createElement("output");value.id="checks";value.textContent=e.data;document.body.replaceChildren(value)}}</script>'
               f'<iframe src="{source}" width="{width}" height="{height}"></iframe>',encoding='utf8')
        options=[str(ENGINE),'--headless','--no-first-run','--no-default-browser-check','--disable-sync',
                 '--disable-extensions','--disable-background-networking','--disable-component-update',
                 '--disable-crash-reporter','--disable-breakpad','--no-pings','--disable-client-side-phishing-detection',
                 '--host-resolver-rules=MAP * ~NOTFOUND','--user-data-dir='+str(temp/'profile'),
                 '--disk-cache-dir='+str(temp/'cache'),'--window-size='+view,'--force-device-scale-factor=1',
                 '--virtual-time-budget=3200','--run-all-compositor-stages-before-draw']
        if test:options.append('--dump-dom')
        else:options.append('--screenshot='+str(temp/'screenshot.png'))
        env={**os.environ,'TMP':tempdir,'TEMP':tempdir,'CHROME_HEADLESS':'1'}
        result=subprocess.run([*options,p.as_uri()+target],capture_output=True,cwd=temp,env=env,
                              creationflags=subprocess.CREATE_NO_WINDOW,timeout=120)
        assert result.returncode==0,('headless exit',result.returncode)
        if test:
            match=re.search(rb'<output id="checks">([^<]+)</output>',result.stdout)
            if not match:raise RuntimeError('No test record')
            info=json.loads(match.group(1))
            print(mode,info,flush=True)
            if mode=='small':assert info.get('w',375)==375
            assert info.get('status')=='verified'
        else:
            img=(temp/'screenshot.png').read_bytes();assert img[:4]==b'\x89PNG'and len(img)>12000
            q=BASE/(mode+'.png')
            assert q.resolve()==q
            q.write_bytes(img)
            print(q.name,len(img),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:
        probe(name)
