"""Python 3.9+ worker. No installation. No GPU work until an inspection is claimed."""
import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

BASE = 'https://192.0.2.10/v1/worker/'
KEY = Path.home()/'.ssh/riboo-v5-worker'


def post(path, data):
    if KEY.stat().st_mode & 0o077:
        raise PermissionError('Worker credential must have mode 600')
    req = urllib.request.Request(BASE+path, data=json.dumps(data).encode(),
        headers={'Authorization':'Bearer '+KEY.read_text().strip(),'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=20) as r:
        return json.load(r) if r.status!=204 else None


def process(job, adapter, gpu):
    if adapter is None:
        return {'verdict':'unavailable'}
    with tempfile.TemporaryDirectory() as directory:
        photo=Path(directory)/'capture.jpg'
        photo.write_bytes(base64.b64decode(job['image'],validate=True))
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,PYTHONDONTWRITEBYTECODE='1')
        p=subprocess.run(['/usr/bin/python3','-B',str(adapter),job['product'],job['step_id'],str(photo)],
                         env=env,timeout=190,stdout=subprocess.PIPE,check=True)
        result=json.loads(p.stdout)
        if result['verdict'] not in ('normal','error','unavailable'):
            raise ValueError('Invalid model result')
        confidence=result.get('confidence')
        if confidence is not None and not 0 <= confidence <= 1:
            raise ValueError('Invalid confidence')
        return {'verdict':result['verdict'],'confidence':confidence}


def work(args):
    job=post('claim',{})
    if not job:
        return False
    try:
        result=process(job,args.adapter,args.gpu)
    except Exception as exc:
        print('Inference failed:',type(exc).__name__,flush=True)
        result={'verdict':'unavailable'}
    answer=post(job['id']+'/result',dict(lease=job['lease'],**result))
    print(job['id'],answer['status'],flush=True)
    return True


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--adapter',type=Path)
    cli.add_argument('--gpu',choices=('0','1'))
    cli.add_argument('--once',action='store_true')
    cli.add_argument('--test-unavailable',action='store_true')
    args=cli.parse_args()
    if args.test_unavailable:
        if args.adapter or not args.once:
            cli.error('Test requires --once and no adapter')
    elif not (args.gpu and args.adapter and args.adapter.is_file()):
        cli.error('Supply --gpu and --adapter pointing to an approved inference script')
    while True:
        try:
            busy=work(args)
        except urllib.error.URLError as exc:
            if args.once or getattr(exc,'code',None) in (401,403):
                raise
            busy=False
        if args.once:
            break
        time.sleep(1 if busy else 5)
