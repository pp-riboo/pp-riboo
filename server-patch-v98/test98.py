"""Local only. No AWS, real keys, school worker or real images."""
import sys, tempfile, secrets, types, hashlib, json, io, time
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
import device98 as d

with tempfile.TemporaryDirectory() as tmp:
    d.DB=str(Path(tmp)/'auth.db')
    fake=types.SimpleNamespace(production=FastAPI,validate=lambda raw:None,rows=lambda data:[('31146',None,'truck-11')])
    old,worker=[secrets.token_hex(24) for _ in range(2)]
    cfg={'worker':d.digest(worker),'clients':[d.digest(old)]}
    with patch.dict(sys.modules,service=fake),patch.object(Path,'read_text',return_value=json.dumps(cfg)):
        import jobs
    jobs.cleanup=lambda: None
    data={}
    class Cursor:
        def execute(self,sql,params):
            if 'INSERT INTO' in sql:
                job,owner,p,s,t,e=params
                data[job]=(owner,dict(id=job,product=p,step_id=s,status='queued',expires=e))
            elif 'owner_hash' in sql:
                job,owner=params
                self.row=data[job][1] if data[job][0]==owner else None
            else:self.row={'n':0}
        def fetchone(self):return self.row
    @contextmanager
    def tx():yield Cursor()
    jobs.transaction=tx
    jobs.ROOT=Path(tmp)
    with patch.object(Path,'read_bytes',return_value=b''):
        app=jobs.production()
    c=TestClient(app,headers={'X-Forwarded-For':'192.0.2.1','X-Riboo-Client':'android-98'})
    def auth(k):return {'Authorization':'Bearer '+k}
    def login(k=None):return c.post('/v1/inspections/session',headers=auth(k) if k else {})
    def submit(k):
        b=io.BytesIO()
        Image.new('RGB',(128,128)).save(b,'PNG')
        return c.post('/v1/inspections?product=31146&step=truck-11',content=b.getvalue(),headers={**auth(k),'Content-Type':'image/png'})
    a=login();assert a.status_code==200 and a.headers['cache-control']=='no-store'
    a=a.json();x=a['access'];r=a['refresh'];y=login().json()['access']
    assert submit(r).status_code==401 and submit(worker).status_code==401
    assert submit(old).status_code==202
    url='/v1/worker/claim?check=true'
    assert c.post(url,headers=auth(x)).status_code==401
    assert c.post(url,headers=auth(worker)).status_code==200
    q=submit(x);assert q.status_code==202
    url='/v1/inspections/'+q.json()['id']
    assert c.get(url,headers=auth(y)).status_code==404
    assert c.get(url,headers=auth(x)).status_code==200
    assert login(x).status_code==401
    assert all(submit(x).status_code==202 for i in range(5))
    assert submit(x).status_code==429
    with d.db() as db:db.execute('UPDATE sessions SET expiry=0')
    assert c.get(url,headers=auth(x)).status_code==401
    new=login(r).json()['access']
    assert c.get(url,headers=auth(new)).status_code==200
    with d.db() as db:db.execute('UPDATE devices SET blocked=1 WHERE id=?',(d.digest(r),))
    assert login(r).status_code==403 and c.get(url,headers=auth(new)).status_code==403
    assert all(login().status_code==200 for i in range(28))
    assert login().status_code==429
    assert all(v.encode() not in Path(d.DB).read_bytes() for v in (x,y,r,new))
    print('PASS: onboarding, legacy device, upload, isolation, worker separation, rate caps, refresh, block, no plaintext in DB')

