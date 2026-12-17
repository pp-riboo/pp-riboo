"""Local Unix socket functionality checks only. No AWS jobs."""
import io,json,math,socket,struct,sys
from pathlib import Path
BASE=Path.home()/'lego-ai/service/v5/runtime'
def send(path,a,b):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
        sock.settimeout(180)
        sock.connect(str(path))
        sock.sendall(struct.pack('!II',len(a),len(b))+a+b)
        with sock.makefile('rb') as fp:return json.loads(fp.readline(8192))
def verify(r):
    x=r.get('error_score')
    if not (r.get('model')=='v5_binary-e25' and r.get('threshold')==0.47
            and type(x) in (float,int) and math.isfinite(x) and 0<=x<=1
            and r.get('state')==('ERROR' if x>=0.47 else 'NORMAL')):
        raise ValueError('V5 output contract')
def probe(call=send):
    from PIL import Image,ImageDraw
    im=Image.new('RGB',(512,512),'white')
    ImageDraw.Draw(im).rectangle((36,185,475,327),fill='gray')
    out=io.BytesIO()
    im.save(out,'PNG')
    data=out.getvalue()
    verify(call(BASE/'pairs-v1/v5.sock',data,data))
    print('V5 synthetic forward OK (epoch 25 protocol)',flush=True)
    r=call(BASE/'camera-r3/photo.sock',b'truck-11',data)
    if r.get('stage')!='truck-11' or r.get('product')!='31146':raise ValueError('R3 protocol')
    if r.get('state')=='RETAKE':
        print('R3 synthetic RETAKE; Blender not verified')
        return
    if r.get('state')=='UNAVAILABLE':
        why=r.get('reason')
        raise RuntimeError(why if why in ('render_failure','classifier_offline','classifier_failure') else 'R3 unavailable')
    verify(r)
    print('R3 and classifier returned a valid score')
if __name__=='__main__':
    try:probe()
    except Exception as exc:
        print('Probe failed',type(exc).__name__,str(exc) if type(exc)==RuntimeError else '')
        sys.exit(2)
