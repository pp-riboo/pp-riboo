"""Black-box QA of the loopback service, without real photo exports or the default browser profile."""
import os
from pathlib import Path
BASE=Path(__file__).resolve().parent/'private'
for name,value in [('MPLCONFIGDIR',BASE/'mpl'),('TORCH_HOME',BASE/'torch'),('WANDB_MODE','disabled'),
                   ('DO_NOT_TRACK','1'),('HF_HUB_OFFLINE','1'),('HF_HUB_DISABLE_TELEMETRY','1')]:os.environ[name]=str(value)
import sys,subprocess,tempfile,http.client,json,re,struct,threading,io
from time import perf_counter
from contextlib import redirect_stdout,redirect_stderr
from session47 import Local47,chosen47,MAX_BYTES,Handler47
from screen41 import ENGINE
from PIL import Image
OUT47=BASE/'v47'/'checks'
BUNDLE=BASE/'v41'/'examples'

def join47(*frames):
    data=list(frames)+[b'']*(3-len(frames))
    return struct.pack('<III',*[len(x)for x in data])+b''.join(data)
def exchange47(s,method='POST',path='/inspect',code=200,body=b'',patch=None):
    conn=http.client.HTTPConnection(s.host,timeout=150)
    headers={'Host':s.host,'Origin':s.url,'X-Riboo':s.nonce,'X-Stage':'truck-40',
             'X-Search':'0','X-Scope':'last','Content-Type':'application/octet-stream'}
    if patch:headers.update(patch)
    try:
        conn.request(method,path,body=body,headers=headers)
        response=conn.getresponse()
        payload=response.read()
        assert response.status==code,(method,code,response.status, str(payload[:88]) if len(payload)<400 else 'unexpected body')
        assert 'no-store'in response.headers['Cache-Control']and not response.headers.get('Set-Cookie')
        assert not response.headers.get('Access-Control-Allow-Origin')and 'DENY'in response.headers['X-Frame-Options']
        if method=='GET' or not payload:return payload
        for bad in [b'127.0.0.1',b'/Users',b'file:',b'photo.png',b'private/',s.nonce.encode(),b'http:']:
            assert bad not in payload
        return json.loads(payload)
    finally:conn.close()

def protocol47(s):
    assert s.url.startswith('http://127.0.0.1:')and s.page==exchange47(s,'GET','/')
    assert b'__SESSION_KEY__'not in s.page and s.page.count(s.nonce.encode())==1
    assert b"connect-src 'self'"in s.page
    assert not exchange47(s,'GET','/inspect',404)
    assert not exchange47(s,'GET','/',403,patch={'Host':'example.invalid'})
    assert not exchange47(s,'OPTIONS','/',501)
    tests=[(403,'Origin','https://example.invalid'),(403,'X-Riboo','inactive'),(403,'Sec-Fetch-Site','cross-site'),
           (415,'Content-Type','application/json'),(400,'X-Search','true'),(400,'X-Part','H999'),
           (400,'X-Scope','all'),(400,'X-Stage','truck-99')]
    for code,key,value in tests:exchange47(s,code=code,patch={key:value},body=b'X'*20)
    invalid=[b'x',join47(b'bad-data'),join47(b'',b'x'),struct.pack('<III',MAX_BYTES+1,0,0)+b'x']
    for value in invalid:assert 'error'in exchange47(s,code=400 if len(value)<=12 else 422,body=value)
    blank=io.BytesIO();Image.new('RGB',(128,128)).save(blank,'PNG')
    assert 'error'in exchange47(s,code=422,body=join47(blank.getvalue()))
    a=(BUNDLE/'truck-before.png').read_bytes()
    assert '같은 사진'in exchange47(s,code=422,body=join47(a,b'',a))['error']
    with s.mutex:assert 'error'in exchange47(s,code=409,body=join47(a))
    assert not exchange47(s,'GET','/identify',404)
    for x in ('nan','-1','1','inf','0.2'*9):
        exchange47(s,path='/identify',code=400,patch={'X-Tap-X':x,'X-Tap-Y':'0'},body=join47(a))
    exchange47(s,path='/identify',code=400,patch={'X-Tap-Y':'0'},body=join47(a))
    exchange47(s,path='/identify',code=422,patch={'X-Tap-X':'0','X-Tap-Y':'.9'},body=join47(a,a))
    print('loopback including point validation passed',flush=True)
def model47(s):
    cases=json.loads((BUNDLE/'selected.json').read_text('utf8'))['cases']
    for key,row in cases.items():
        a,b=[(BUNDLE/(key+'-'+post+'.png')).read_bytes()for post in ['before','after']]
        start=perf_counter()
        res=exchange47(s,body=join47(a,b'',b),patch={'X-Stage':row['stage'],'X-Search':'1'if key=='truck'else'0'})
        assert res['target']==row['stage']and not res['automatic']and res['model']=='39-ordinary-e5'
        first=res['first'];after=res['again']
        for one in first,after:
            assert one['automatic']is False
            if one['suggested']:assert one['status']=='REVIEW_PART' and all(0<=x<=1 for x in one['point'])
            else:assert one['point']is None
        if key=='truck':
            assert first['suggested']=='T113'and after['status']=='NO_ALERT'and res['recheck']=='SIGNAL_CLEARED_ONLY'
            assert after['tracked']['uid']=='T113'and res['visible']['stages'][0]=='truck-40'
        print('rendered',key,first['status'],first['suggested'],after['status'],res['recheck'],round(perf_counter()-start,2),flush=True)
    a,b=[(BUNDLE/('truck-'+post+'.png')).read_bytes()for post in ['before','after']]
    # Deliberately conflicting one-view pair for control flow, not evidence of a calibrated multiview capture.
    res=exchange47(s,body=join47(a,b),patch={'X-Part':'T113','X-Scope':'whole'})
    assert res['views']in ('ONE_VIEW_ONLY','UNRESOLVED','DISAGREE','SAME_SITE_REVIEW')and 'recheck'not in res
    print('angle branch',res['views'],res['angle']['tracked']['uid'],flush=True)

class ForQA47(Handler47):
    # Only enabled in this test process. Hold the load event until asynchronous decode
    # and actual GPU work finish, even on hosts whose virtual browser clock jumps.
    def do_GET(self):
        if self.path=='/waiting'and self.permitted():
            self.server.done.wait(165)
            return self.send_error(204)
        if self.path=='/finished'and self.permitted():
            self.server.done.set()
            return self.send_error(204)
        return super().do_GET()

PROBE47=r"""
<img hidden src="/waiting" alt="">
<script>
(async()=>{
 const log={};
 const check=(x,name)=>{if(!x)throw Error(name)};
 const put=async(slot,i)=>{
  const p=$('file47'),before=p.click;
  p.click=()=>{};
  if($('slot47'+slot).dataset.filled==='1'){$('slot47'+slot).click();$('change47').click()}
  else $('slot47'+slot).click();
  p.click=before;
  const url=D.examples.truck.images[i],data=atob(url.split(',')[1]),type=url.slice(5,url.indexOf(';'));
  const file=new File([Uint8Array.from(data,t=>t.charCodeAt(0))],"photo.png",{type});
  const tr=new DataTransfer();tr.items.add(file);p.files=tr.files;await p.onchange();
  check(!p.files.length&&$('slot47'+slot).dataset.filled==='1','file-'+slot)
 };
 try{
  check(!$('livepanel').hidden&&$('guidepanel').hidden&&$('run47').disabled&&gl,'initial');
  check(stage==='truck-40','stage');
  await put(0,0);await put(2,1);
  const send=window.fetch;let runs=0;
  window.fetch=(url,opts)=>{
   check(url==='/inspect'&&opts.headers['X-Stage']==='truck-40','wrong stage');
   check(opts.body instanceof Blob&&!JSON.stringify(opts.headers).includes('photo.png'),'request');runs++;
   return send(url,opts)
  };
  await $('run47').onclick();
  check(runs===1&&$('feedback47').textContent.includes('T113')&&uid==='T113'&&paint,'signal');
  check($('detail47').textContent.includes('사라졌어요')&&!$('mark47').hidden,'compare');
  $('slot472').click();check($('mark47').hidden&&!paint&&$('feedback47').textContent.includes('경고가 없어요'),'after');
  $('slot470').click();$('view47').click();$('show3d47').click();
  check(uid==='T113'&&!$('playbar').hidden,'guide');draw();
  check(gl.getError()===gl.NO_ERROR,'webgl');
  const r=$('mark47').getBoundingClientRect(),p=$('photo47').getBoundingClientRect();
  check(r.x+r.width/2>p.x&&r.x+r.width/2<p.right&&r.y+r.height/2>p.y&&r.y+r.height/2<p.bottom,'point');
  check(document.documentElement.scrollWidth<=innerWidth+1,'overflow');
  log.width=innerWidth;log.marker=true;
  if(KEEP47){
   document.documentElement.dataset.checked='signal';window.scrollTo(0,0);await send('/finished');return
  }
  check(!$('expect55').hidden,'projected');
  $('expect55').click();
  check($('look54').open&&!$('opacity55').hidden&&$('hint54').textContent.includes('없는 부품'),'reference label');
  check($('picks54').textContent.includes('T113'),'first focus');
  const c55=$('tap54'),beforeBox=c55.getBoundingClientRect();
  const cx55=(r.x+r.width/2-p.x)/p.width,cy55=(r.y+r.height/2-p.y)/p.height;
  const click55=(x,y)=>{
   const u55=c55.getBoundingClientRect();
   check(Math.abs(u55.y-beforeBox.y)<2&&Math.abs(u55.width-beforeBox.width)<2,'stable-overlay');
   return c55.onclick({clientX:u55.x+x*u55.width,clientY:u55.y+y*u55.height})
  };
  await click55(0,0);check(!$('where54').children.length,'outside map');
  await click55(cx55,cy55);
  check($('where54').children.length&&$('picks54').textContent.includes('T113'),'manual-'+$('picks54').textContent);
  check(runs===1&&uid==='T113'&&stage==='truck-40','local');
  const draw55=c55.getContext('2d'),before55=draw55.getImageData(0,0,384,384).data;
  $('fade55').value='0';$('fade55').oninput();
  const after55=draw55.getImageData(0,0,384,384).data;
  check(after55.some((v,i)=>v!==before55[i]),'fade');
  $('fade55').value='80';$('fade55').oninput();
  log.overlay=true;
  if(SHOW55){
   document.documentElement.dataset.checked='signal';window.scrollTo(0,0);await send('/finished');return
  }
  $('where54').firstElementChild.click();
  check(!$('look54').open&&!$('mark47').hidden&&uid==='T113'&&paint&&!$('aid47').hidden,'resume');
  $('expect55').click();$('close54').click();check(!$('look54').open&&$('tap54').width===1,'reshow');
  $('whole47').click();check($('mark47').hidden&&$('detail47').textContent===''&&$('expect55').hidden,'scope');
  $('last47').click();await put(2,0);
  await $('run47').onclick();check($('feedback47').textContent.includes('같은 사진'),'duplicate');
  $('remove47').click();check($('slot472').dataset.filled==='0','remove');
  const pending=$('run47').onclick();$('next').click();await pending;
  check(stage==='truck-41'&&$('feedback47').textContent===''&&$('mark47').hidden,'stale');
  $('guide').click();check($('livepanel').hidden&&!$('guidepanel').hidden&&$('photo47').width===1,'clear');
  $('demo').click();check(trial&&$('livepanel').hidden,'demo');
  $('live47').click();check(!trial&&!$('livepanel').hidden&&$('run47').disabled,'return');
  check(runs===3,'requests');window.fetch=send;
  check($('point54').hidden&&!$('look54').open,'no photo');
  await put(0,0);$('point54').click();
  const target=$('tap54');
  const tap=(x,y)=>{
   const r=target.getBoundingClientRect();
   return target.onclick({clientX:r.x+x*r.width,clientY:r.y+y*r.height})
  };
  const old=target.clientWidth;
  check($('look54').open&&old>40&&target.width===384,'dialog');
  $('plus54').click();check(target.clientWidth>old*1.8,'magnify');
  $('minus54').click();check(target.clientWidth===old,'shrink');
  const previous=stage;
  await tap(0,0);
  check(!$('picks54').children.length&&$('note54').textContent.includes('윤곽을 찾지 못했어요'),'outside');
  let asks=0;
  window.fetch=(url,opts)=>{
   check(url==='/identify'&&!('X-Stage'in opts.headers)&&!('X-Part'in opts.headers),'anonymous');
   asks++;return send(url,opts)
  };
  await tap(.58724,.51432);window.fetch=send;
  check(asks===1&&$('picks54').children.length===3&&!$('where54').children.length,'candidates');
  check(previous===stage&&!trial,'unapproved');
  const first=$('picks54').firstElementChild;
  first.click();
  check($('where54').children.length&&$('look54').scrollWidth<=$('look54').clientWidth+1,'steps');
  const id=$('where54').firstElementChild.textContent.split(' · ').pop();
  check(first.querySelector('b').textContent.includes(D.parts[id].design),'number');
  if(SHOW54){
   document.documentElement.dataset.checked='signal';window.scrollTo(0,0);await send('/finished');return
  }
  $('where54').firstElementChild.click();
  check(!$('look54').open&&uid===id&&stage===D.parts[id].at&&paint&&!trial,'target');
  check($('slot470').dataset.filled==='1'&&$('mark47').hidden&&$('feedback47').textContent.includes(id),'fresh');
  check(target.width===1&&!$('picks54').children.length,'wipe');
  draw();check(gl.getError()===gl.NO_ERROR,'scene');
  $('point54').click();const late=tap(.58724,.51432);$('close54').click();await late;
  check(!$('look54').open&&!$('picks54').children.length&&target.width===1,'cancel');
  $('clear47').click();check($('point54').hidden&&$('photo47').width===1,'end');
  log.point=true;log.checked=true;
 }catch(e){log.issue=String(e.message).slice(0,72);log.state=$('feedback47')?.textContent?.slice(0,100)}
 const o=document.createElement('output');o.id='check47';o.textContent=JSON.stringify(log);document.body.replaceChildren(o);
 await done47('/finished');
})();
</script>
"""
def browser47(s,mode):
    keep=mode in ('live','part','narrow','overlay','phone')
    assert mode in ('live','ui','compact','part','narrow','overlay','phone')and ENGINE.is_file()and OUT47.resolve()==OUT47
    OUT47.mkdir(exist_ok=True,parents=True)
    shell=s.page
    test=PROBE47.replace('KEEP47','true'if mode=='live' else 'false').replace('SHOW54','true'if mode in ('part','narrow') else 'false')
    test=test.replace('SHOW55','true'if mode in ('overlay','phone')else 'false')
    test=test.replace('const log={};','const log={},done47=window.fetch.bind(window);')
    s.done=threading.Event()
    s.RequestHandlerClass=ForQA47
    s.page=shell.replace(b'img-src data:;',b"img-src 'self' data:;").replace(b'</body>',test.encode()+b'</body>')
    try:
        with tempfile.TemporaryDirectory(dir=OUT47,ignore_cleanup_errors=True)as path:
            temp=Path(path)
            size='564,1280'if mode in ('compact','narrow','phone')else '1370,1110'
            cmd=[str(ENGINE),'--headless','--no-first-run','--no-default-browser-check','--disable-sync',
                 '--disable-extensions','--disable-background-networking','--disable-component-update',
                 '--disable-crash-reporter','--disable-breakpad','--no-pings','--disable-client-side-phishing-detection',
                 '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1','--no-proxy-server',
                 '--user-data-dir='+str(temp/'profile'),'--disk-cache-dir='+str(temp/'cache'),
                 '--window-size='+size,'--force-device-scale-factor=1','--virtual-time-budget=27000',
                 '--run-all-compositor-stages-before-draw','--dump-dom']
            if keep:cmd.append('--screenshot='+str(temp/'live.png'))
            env={**os.environ,'TMP':path,'TEMP':path,'CHROME_HEADLESS':'1'}
            p=subprocess.run([*cmd,s.url+'/'],capture_output=True,cwd=temp,env=env,creationflags=subprocess.CREATE_NO_WINDOW,timeout=200)
            assert p.returncode==0,p.returncode
            result=re.search(rb'<output id="check47">([^<]+)</output>',p.stdout)
            if result:
                data=json.loads(result.group(1))
                print(mode,data,flush=True)
                assert data.get('checked')and not keep
            elif keep and b'data-checked="signal"' in p.stdout:
                image=(temp/'live.png').read_bytes()
                assert len(image)>12000 and image.startswith(b'\x89PNG')
                output=OUT47/(mode+'.png')
                assert output.resolve()==output
                output.write_bytes(image)
                print(output.name,len(image),flush=True)
            else:
                print('probe state',len(p.stdout),s.done.is_set(),b'live47' in p.stdout,b'photo47' in p.stdout,
                       p.stdout.count(b'data-filled="1"'),b'check47' in p.stdout,flush=True)
                raise RuntimeError('probe missing')
    finally:
        s.done.set();s.RequestHandlerClass=Handler47;s.page=shell

def run47(names):
    assert names and set(names)<=set('transport model ui compact live part narrow overlay phone'.split())
    with redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
        engine=None if names==['transport']else chosen47()
    with Local47(engine)as service:
        th=threading.Thread(target=service.serve_forever,daemon=True)
        th.start()
        try:
            protocol47(service)
            for name in names:
                if name=='model':model47(service)
                elif name!='transport':browser47(service,name)
        finally:service.shutdown();th.join(5)
    print('closed',flush=True)
if __name__=='__main__':run47(sys.argv[1:])
