"""Optional, ephemeral PC preview. Only IPv4 loopback, no third-party web resources or image persistence."""
import argparse
from contextlib import redirect_stdout,redirect_stderr
import io,json,os,secrets,struct,sys,threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from time import monotonic

from inspect47 import Bad41,MAX_BYTES,analyze47,chosen47,validate47
from manual41 import IDENTIFIER,RESULT,ROOT

PANEL47=ROOT/'panel47.html'
MAX_REQUEST47=3*MAX_BYTES+12
def page47(secret):
    shell=RESULT.read_text('utf8')
    assert RESULT.resolve()==RESULT and shell.startswith(IDENTIFIER) and shell.count("connect-src 'none'")==1
    ext=PANEL47.read_text('utf8')
    assert ext.count('__SESSION_KEY__')==1
    ext=ext.replace('__SESSION_KEY__',secret)
    shell=shell.replace("connect-src 'none'","connect-src 'self'")
    assert shell.count('</body>')==1
    return shell.replace('</body>',ext+'\n</body>').encode('utf8')

def unpack47(raw):
    if not (12<len(raw)<=MAX_REQUEST47):raise Bad41('사진 크기를 확인해 주세요.')
    sizes=struct.unpack_from('<III',raw)
    if sum(sizes)!=len(raw)-12 or max(sizes)>MAX_BYTES or sizes[0]<1:raise Bad41('처음 사진과 파일 크기를 확인해 주세요.')
    files={};at=12
    for key,count in zip(('first','angle','again'),sizes):
        if count:files[key]=raw[at:at+count]
        at+=count
    return files

class Local47(ThreadingHTTPServer):
    daemon_threads=True
    allow_reuse_address=False
    def __init__(self,engine,port=0,*,preview=None):
        self.nonce=secrets.token_urlsafe(32)
        self.preview=preview
        self.page=page47(self.nonce)
        if preview is not None:self.page=preview.page(self.page)
        self.engine=engine
        self.mutex=threading.Lock()
        self.active=monotonic()
        self.timeout=1.0
        super().__init__(('127.0.0.1',port),Handler47)
        self.host='127.0.0.1:'+str(self.server_address[1])
        self.url='http://'+self.host
    def handle_error(self,*args):
        # Suppress raw request bytes, address and traceback even if the browser disconnects.
        return
    def verify_request(self,request,client_address):
        request.settimeout(12.)
        return client_address[0]=='127.0.0.1'

class Handler47(BaseHTTPRequestHandler):
    server_version='Riboo'
    sys_version=''
    protocol_version='HTTP/1.0'
    def log_message(self,*args):pass
    def send_error(self,code,*args,**kwargs):
        self.answer(code,b'','text/plain')
    def answer(self,code,payload,mime):
        self.close_connection=True
        self.send_response_only(code)
        for k,t in [('Content-Type',mime),('Content-Length',str(len(payload))),('Cache-Control','private, no-store'),
                    ('X-Content-Type-Options','nosniff'),('X-Frame-Options','DENY'),('Content-Security-Policy',"frame-ancestors 'none'"),
                    ('Referrer-Policy','no-referrer'),('Cross-Origin-Resource-Policy','same-origin'),('Connection','close')]:self.send_header(k,t)
        self.end_headers()
        if self.command!='HEAD':self.wfile.write(payload)
    def reply(self,code,data):
        self.answer(code,json.dumps(data,ensure_ascii=False,allow_nan=False).encode('utf8'),'application/json; charset=utf-8')
    def permitted(self):
        return self.headers.get_all('Host')==[self.server.host]and self.headers.get('Sec-Fetch-Site','none')in ('none','same-origin')
    def do_GET(self):
        if not self.permitted():return self.send_error(403)
        if self.path=='/favicon.ico':return self.send_error(204)
        if self.path!='/':return self.send_error(404)
        self.server.active=monotonic()
        self.answer(200,self.server.page,'text/html; charset=utf-8')
    def do_POST(self):
        s=self.server
        identify=self.path=='/identify'
        locate=s.preview is not None and self.path=='/locate'
        if (not locate and self.path not in ('/inspect','/identify')) or not self.permitted()or self.headers.get_all('Origin')!=[s.url]:return self.send_error(403)
        if not secrets.compare_digest(self.headers.get('X-Riboo','').encode('utf8'),s.nonce.encode('utf8')):return self.send_error(403)
        if self.headers.get_all('Content-Type')!=['application/octet-stream']or 'Transfer-Encoding'in self.headers:return self.send_error(415)
        try:
            size,=self.headers.get_all('Content-Length')or []
            if not size.isascii()or not size.isdecimal()or not 12<int(size)<=MAX_REQUEST47:raise ValueError
            if locate:
                if int(size)>12+MAX_BYTES:raise ValueError
                item,=self.headers.get_all('X-Object')or ['auto']
                if item not in ('auto','all','0','1','2','3','4'):raise ValueError
            elif identify:
                if int(size)>12+MAX_BYTES:raise ValueError
                sx,=self.headers.get_all('X-Tap-X')or []
                sy,=self.headers.get_all('X-Tap-Y')or []
                if len(sx)>22 or len(sy)>22:raise ValueError
                x,y=float(sx),float(sy)
                if not (0<=x<1 and 0<=y<1):raise ValueError
            else:
                stage,=self.headers.get_all('X-Stage')or []
                scope,=self.headers.get_all('X-Scope')or []
                option,=self.headers.get_all('X-Search')or []
                if option not in ('0','1'):raise ValueError
                part=self.headers.get('X-Part','')or None
                validate47(stage,scope,option=='1',part)
                task,=self.headers.get_all('X-Review') or ['parts']
                if task!='parts' and (s.preview is None or task not in ('join','references') or part or option!='0'):raise ValueError
        except (ValueError,Bad41):return self.reply(400,dict(error='검사할 단계와 사진을 다시 확인해 주세요.'))
        if not s.mutex.acquire(blocking=False):return self.reply(409,dict(error='진행 중인 검사가 끝난 뒤 다시 시도해 주세요.'))
        try:
            payload=self.rfile.read(int(size))
            if len(payload)!=int(size):raise Bad41('전송된 사진을 확인해 주세요.')
            album=not (locate or identify)and task=='references'
            files=s.preview.unpack_album(payload) if album else unpack47(payload)
            with redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
                if identify or locate:
                    if set(files)!={'first'}:raise Bad41('부품을 찾을 사진 한 장을 골라 주세요.')
                    if locate:result=s.preview.locate(s.engine,files['first'],item)
                    elif s.preview is not None:result=s.preview.identify(s.engine,files['first'],x,y)
                    else:
                        from point54 import identify54
                        result=identify54(s.engine,files['first'],x,y)
                elif s.preview is not None:result=s.preview.inspect(s.engine,files,stage,scope,option=='1',part,task=task)
                else:result=analyze47(s.engine,files,stage,scope,option=='1',part,include_reference=True)
            self.reply(200,result)
        except Bad41 as e:self.reply(422,dict(error=str(e)))
        except (TimeoutError,ConnectionError):pass
        except Exception:self.reply(500,dict(error='검사를 완료하지 못했습니다. 사진과 모델을 확인해 주세요.'))
        finally:
            s.active=monotonic();s.mutex.release()

def entry47(preview=None):
    p=argparse.ArgumentParser(description='31146 로컬 분석 화면입니다. 인터넷 공개 또는 배포 기능은 없습니다.')
    p.add_argument('--open',action='store_true',help='준비 후 기본 브라우저로 엽니다.')
    args=p.parse_args()
    try:
        print('31146 연구용 모델을 준비합니다. 사진은 이 PC의 메모리에서만 분석합니다.',flush=True)
        with redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
            engine=chosen47()
        with Local47(engine,preview=preview)as service:
            print('브라우저에서 열기  '+service.url+'/',flush=True)
            print('종료는 Ctrl+C입니다. 30분 동안 사용하지 않으면 자동으로 종료됩니다.',flush=True)
            if args.open:
                import webbrowser
                webbrowser.open_new_tab(service.url+'/')
            while service.mutex.locked()or monotonic()-service.active<1800:service.handle_request()
    except KeyboardInterrupt:pass
    except Exception:
        print('검사 화면을 시작할 수 없습니다. 3D 가이드와 가중치, CUDA 환경을 확인해 주세요.')
        return 3
    return 0
if __name__=='__main__':raise SystemExit(entry47())
