"""Outbound bridge for ceprj2. Standard library only. No GPU imports."""
import argparse
import base64
import fcntl
import json
import math
import os
from pathlib import Path
import re
import socket
import struct
import time
import urllib.error
import urllib.request

BASE = 'https://192.0.2.10/v1/worker/'
ROOT = Path.home() / 'lego-ai/service/v5/runtime'
CAM = ROOT / 'camera-r3/photo.sock'
MODEL = ROOT / 'pairs-v1/v5.sock'
KEY = Path.home() / '.ssh/riboo-v5-worker'
STEPS = {f'{name}-{i:02d}' for name,n in [('truck',63),('helicopter',33)] for i in range(1,n+1)}

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args):
        return None

http = urllib.request.build_opener(NoRedirect())

def post(path, body):
    if KEY.is_symlink() or KEY.stat().st_uid != os.getuid() or KEY.stat().st_mode & 0o077:
        raise PermissionError('Check worker key ownership and permissions')
    request = urllib.request.Request(BASE+path, data=json.dumps(body).encode(),
        headers={'Authorization':'Bearer '+KEY.read_text().strip(),'Content-Type':'application/json'})
    with http.open(request,timeout=15) as response:
        if response.status == 204:
            return None
        return json.load(response)

def check():
    for path in (CAM, MODEL):
        if not path.is_socket() or path.stat().st_uid != os.getuid():
            raise RuntimeError('Missing local service: '+path.name)
    info=post('claim?product=31146&check=true',{})
    if info != dict(protocol='riboo-r3-v1',product='31146',stages=96):
        raise RuntimeError('Wrong AWS protocol or stage catalog')
    print('AWS AUTH OK | R3 + V5 sockets present | 31146 96 stages',flush=True)

def infer(job):
    stage=job['step_id']
    if job['product']!='31146' or stage not in STEPS:
        raise ValueError('Unsupported stage')
    tag=stage.encode('ascii')
    photo=base64.b64decode(job['image'],validate=True)
    if not 0<len(photo)<=64*1024**2:
        raise ValueError('Invalid image')
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as conn:
        conn.settimeout(180)
        conn.connect(str(CAM))
        conn.sendall(struct.pack('!II',len(tag),len(photo))+tag+photo)
        with conn.makefile('rb') as stream:
            result=json.loads(stream.readline(8192))
    if result.get('product')!='31146' or result.get('stage')!=stage:
        return 'unavailable'
    state=result.get('state')
    if state=='RETAKE':
        return 'retake'
    if state in ('NORMAL','ERROR'):
        score=result.get('error_score')
        if (result.get('model')=='v5_binary-e25' and result.get('threshold')==0.47
                and type(score) in (int,float) and math.isfinite(score) and 0<=score<=1
                and (score>=0.47)==(state=='ERROR')):
            return state.lower()
    return 'unavailable'

def cycle():
    if not all(p.is_socket() for p in (CAM,MODEL)):
        raise RuntimeError('R3/V5 offline')
    job=post('claim?product=31146',{})
    if not job:
        return False
    if not re.fullmatch('[a-f0-9]{32}',job['id']):
        raise ValueError('Invalid job id')
    try:
        verdict=infer(job)
    except (OSError,ValueError,KeyError,TypeError,AttributeError) as exc:
        print('R3 failure',type(exc).__name__,flush=True)
        verdict='unavailable'
    for attempt in range(2):
        try:
            answer=post(job['id']+'/result',dict(lease=job['lease'],verdict=verdict))
            print(job['id'],answer['status'],verdict,flush=True)
            return True
        except urllib.error.HTTPError as exc:
            if exc.code<500 or attempt:
                raise
        except OSError:
            if attempt:
                raise
        time.sleep(2)

def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['check','once','run'])
    args=parser.parse_args()
    check()
    if args.mode=='check':
        return
    with (ROOT/'aws-r3.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                busy=cycle()
                if args.mode=='once':
                    if not busy:
                        print('No pending 31146 job')
                    return
                time.sleep(1 if busy else 5)
            except (OSError,RuntimeError) as exc:
                code=getattr(exc,'code',None)
                if args.mode=='once' or code in (401,403):
                    raise
                print('Retrying',code or type(exc).__name__,flush=True)
                time.sleep(15)

if __name__=='__main__':
    main()
