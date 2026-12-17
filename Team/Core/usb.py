"""One local, USB-forwarded photo at a time. No cloud endpoint, browser clients, request logs or file paths."""
import sys,os
from pathlib import Path
BASE=Path(__file__).resolve().parent
os.chdir(BASE)
for k,v in dict(PIP_DISABLE_PIP_VERSION_CHECK='1',HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',DO_NOT_TRACK='1',MPLCONFIGDIR=str(BASE/'cache/mpl'),TORCH_HOME=str(BASE/'cache/torch'),PYTHONDONTWRITEBYTECODE='1').items():os.environ[k]=v
from http.server import HTTPServer,BaseHTTPRequestHandler
import json,secrets,time,subprocess,contextlib,io,re,threading
PORT=47181
import shutil
SDK=Path(shutil.which('adb.exe') or (BASE/'platform-tools/adb.exe')).resolve()
def adb(cmd):
    assert SDK.resolve()==SDK and SDK.is_file()
    p=subprocess.run([str(SDK),'-d']+cmd,capture_output=True,timeout=15,creationflags=subprocess.CREATE_NO_WINDOW)
    if p.returncode:raise RuntimeError('USB')
    return p.stdout
class Receiver(HTTPServer):
    allow_reuse_address=False
    def __init__(self,engine,port=PORT):
        self.engine=engine;self.tokens={};self.events=0
        super().__init__(('127.0.0.1',port),Handler,bind_and_activate=False)
        self.server_bind();self.server_activate()
    def server_bind(self):
        self.socket.bind(self.server_address)
        self.server_address=self.socket.getsockname()
        self.server_name='127.0.0.1';self.server_port=self.server_address[1]
    def handle_error(self,request,client_address):pass
class Handler(BaseHTTPRequestHandler):
    timeout=8
    def log_message(self,*args):pass
    def log_request(self,*args):pass
    def version_string(self):return 'Riboo'
    def send_error(self,code,*args,**kwargs):self.response(code,{})
    def response(self,code,payload):
        raw=json.dumps(payload,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
        self.send_response_only(code)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(raw)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Connection','close');self.end_headers()
        self.close_connection=True
        try:self.wfile.write(raw)
        except OSError:pass
    def accepted(self):
        return bool(self.client_address[0]=='127.0.0.1'and self.headers.get_all('Host')==['127.0.0.1:'+str(self.server.server_port)]
                and self.headers.get_all('X-Riboo')==['guide-81'] and not any(k in self.headers for k in ['Origin','Referer','Sec-Fetch-Site','Transfer-Encoding','Cookie','Authorization']))
    def do_GET(self):
        if self.path!='/v81/ready'or not self.accepted():return self.response(403,{})
        now=time.monotonic();s=self.server
        s.tokens={k:v for k,v in s.tokens.items()if v>now}
        if len(s.tokens)>=24:s.tokens.clear()
        ticket=secrets.token_hex(16)
        s.tokens[ticket]=now+20
        return self.response(200,dict(version=81,ticket=ticket))
    def do_POST(self):
        if self.path!='/v81/inspect'or not self.accepted():return self.response(403,{})
        token=self.headers.get('X-Photo-Ticket','')
        if self.server.tokens.pop(token,0)<time.monotonic():return self.response(403,{})
        n=self.headers.get_all('Content-Length',[])
        if len(n)!=1 or not re.fullmatch('[0-9]{1,7}',n[0])or not 0<int(n[0])<=6000000:return self.response(413,{})
        if self.headers.get('Content-Type')!='image/png':return self.response(415,{})
        from core92 import analyze,Bad41,catalog
        stage=self.headers.get('X-Stage','');mode=self.headers.get('X-View','')
        prior=self.headers.get('X-Location','')
        evidence=self.headers.get_all('X-Needs-Reference')or[]
        if evidence and (evidence!=['1']or mode!='again'or not prior):return self.response(400,{})
        if stage not in catalog()or mode not in ('first','angle','again') or len(prior)>5:return self.response(400,{})
        try:
            raw=self.rfile.read(int(n[0]))
            if len(raw)!=int(n[0]):return self.response(400,{})
            reply=analyze(self.server.engine,raw,stage,mode,prior,require_reference=bool(evidence))
            self.server.events+=1
            return self.response(200,reply)
        except (OSError,ValueError,Bad41):return self.response(422,{})
        except Exception:return self.response(503,{})
def main():
    from core92 import boot
    usb=sys.argv[1:]==['usb']
    assert usb or sys.argv[1:]==['local']
    print('31146 · GPU 모델을 불러오는 중입니다.',flush=True)
    with contextlib.redirect_stderr(io.StringIO()),contextlib.redirect_stdout(io.StringIO()):engine=boot()
    key='tcp:'+str(PORT)
    with Receiver(engine)as server:
        linked=False
        try:
            if usb:
                adb(['reverse','--no-rebind',key,key]);linked=True
            print('READY · 31146 검사 준비 완료 · 종료는 Ctrl+C',flush=True)
            server.serve_forever(.35)
        finally:
            if linked:
                try:adb(['reverse','--remove',key])
                except Exception:pass
if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:pass
    except Exception as err:
        print('연결을 시작할 수 없습니다. USB 승인, 연결 기기 수, GPU 모델 준비 상태와 중복 실행을 확인하세요.',type(err).__name__)
        sys.exit(1)
