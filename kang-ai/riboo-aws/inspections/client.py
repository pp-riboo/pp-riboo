"""Send a single authorized inspection and poll for a verdict."""
import argparse
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request

URL='https://192.0.2.10/v1/inspections'
KEY=Path.home()/'.ssh/riboo-v5-device'


def request(url, data=None):
    headers={'Authorization':'Bearer '+KEY.read_text().strip()}
    if data:
        headers['Content-Type']='image/png' if data.startswith(b'\x89PNG') else 'image/jpeg'
    with urllib.request.urlopen(urllib.request.Request(url,data=data,headers=headers),timeout=25) as r:
        return json.load(r)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('product')
    cli.add_argument('step')
    cli.add_argument('photo',type=Path)
    cli.add_argument('--wait',action='store_true')
    a=cli.parse_args()
    params=urllib.parse.urlencode({'product':a.product,'step':a.step})
    job=request(URL+'?'+params,a.photo.read_bytes())
    print(job,flush=True)
    while a.wait and job['status'] in ('queued','running'):
        time.sleep(5)
        job=request(URL+'/'+job['id'])
    if a.wait:
        print(job)
