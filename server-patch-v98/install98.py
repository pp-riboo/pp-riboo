"""Apply only to the known RIBOO pilot layout, from a reviewed copy."""
import re, hashlib, sys, os, shutil, tempfile, subprocess, time, json, urllib.request
from pathlib import Path
from datetime import datetime

BASE=Path('/opt/riboo-pilot')
HERE=Path(__file__).resolve().parent
unit='riboo-pilot.service'
drop=Path('/etc/systemd/system/riboo-pilot.service.d/session98.conf')
jobs=BASE/'jobs.py'
module=BASE/'device98.py'
schema=BASE/'auth98.sql'
marker='    location = /v1/inspections {'
addition="""    location = /v1/inspections/session {
        limit_req zone=api burst=10 nodelay;
        client_max_body_size 1k;
        proxy_pass http://127.0.0.1:8000;
    }
"""

def run(*args):
    subprocess.run(args,check=True)

def require(ok,msg):
    if not ok:raise SystemExit(msg)

def save(path,data,mode):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(data)
        os.fchmod(f.fileno(),mode)
    os.replace(f.name,path)

def restart():
    run('nginx','-t')
    run('systemctl','daemon-reload')
    run('systemctl','restart',unit)
    for _ in range(25):
        try:
            with urllib.request.urlopen('http://127.0.0.1:8000/healthz',timeout=2) as r:
                if json.load(r).get('mode')=='guides-and-inspection-queue':break
        except Exception:pass
        time.sleep(1)
    else:raise RuntimeError('Health check failed')
    run('systemctl','reload','nginx')

def active_site(dump):
    matches=[]
    for section in dump.split('# configuration file ')[1:]:
        name,_,body=section.partition(':\n')
        if marker in body and '127.0.0.1:8000' in body:
            matches.append(name)
    require(len(matches)==1,'Expected exactly one active RIBOO nginx site. Review nginx -T locally.')
    return matches[0]

def rollback(backup):
    require(os.geteuid()==0 and re.fullmatch('/var/backups/riboo98-[0-9]{8}-[0-9]{6}',backup),'Bad backup path')
    folder=Path(backup)
    require(not folder.is_symlink() and folder.stat().st_uid==0,'Invalid backup')
    manifest=json.loads((folder/'applied.json').read_text())
    conf=Path(manifest['site'])
    require(str(conf.resolve()).startswith('/etc/nginx/'),'Invalid site')
    for p in (conf,jobs,drop,module,schema):
        require(hashlib.sha256(p.read_bytes()).hexdigest()==manifest[str(p)],'Files changed since deploy. Review manually.')
    shutil.copy2(folder/'jobs.py',jobs)
    shutil.copy2(folder/'nginx.conf',conf)
    for p in (drop,module,schema):p.unlink()
    restart()
    print('Rollback complete. Auth DB retained.')

def apply(conf,live):
    if conf=='auto':
        conf=active_site(subprocess.check_output(['nginx','-T'],text=True))
    conf=Path(conf).resolve(strict=True)
    require(str(conf).startswith('/etc/nginx/'),'Expected active nginx site under /etc/nginx')
    require(os.geteuid()==0,'Run as root')
    require(not drop.exists() and not module.exists() and not schema.exists(),'Already installed or unexpected layout')
    text=conf.read_text()
    require(text.count(marker)==1 and 'proxy_set_header X-Forwarded-For $remote_addr;' in text and '/inspections/session' not in text and 'zone=api:' in text,'Review nginx manually')
    import hashlib
    require(hashlib.sha256(jobs.read_text().encode()).hexdigest()==(HERE/'baseline.sha256').read_text().split()[0],'Live jobs.py differs. Review diff and merge manually.')
    svc=subprocess.check_output(['systemctl','cat',unit],text=True)
    require('User=riboo-pilot' in svc and 'jobs:production' in svc and '--host 127.0.0.1' in svc and '--port 8000' in svc and 'WorkingDirectory=/opt/riboo-pilot' in svc,'Check service layout')
    run('nginx','-t')
    run(str(BASE/'.venv/bin/python'),'-B','-c','import sqlite3,fastapi,pymysql,PIL')
    require('proxy_pass http://127.0.0.1:8000;' in text,'Review proxy')
    check = """import sqlite3,sys
from pathlib import Path
for name in ('device98.py','jobs.py'):
    compile(Path(name).read_bytes(),name,'exec')
assert sqlite3.sqlite_version_info >= (3,24)
c=sqlite3.connect(':memory:')
c.executescript(Path('auth98.sql').read_text())
"""
    subprocess.run([str(BASE/'.venv/bin/python'),'-I','-B','-c',check],cwd=HERE,check=True)
    with urllib.request.urlopen('http://127.0.0.1:8000/healthz',timeout=5) as r:
        require(json.load(r).get('mode')=='guides-and-inspection-queue','Existing queue unhealthy')
    if not live:
        print('Preflight passed. Review changes before --apply.')
        return
    backup=Path('/var/backups')/datetime.now().strftime('riboo98-%Y%m%d-%H%M%S')
    backup.mkdir(mode=0o700)
    shutil.copy2(jobs,backup/'jobs.py')
    shutil.copy2(conf,backup/'nginx.conf')
    print('Backup:',backup)
    mode=conf.stat().st_mode&0o777
    try:
        drop.parent.mkdir(exist_ok=True)
        save(drop,b'[Service]\nStateDirectory=riboo-auth98\nStateDirectoryMode=0700\n',0o644)
        save(schema,(HERE/schema.name).read_bytes(),0o644)
        save(module,(HERE/'device98.py').read_bytes(),0o644)
        save(jobs,(HERE/'jobs.py').read_bytes(),0o644)
        save(conf,text.replace(marker,addition+marker).encode(),mode)
        restart()
        # Reject an invalid protocol without creating any real credentials.
        import http.client
        c=http.client.HTTPConnection('127.0.0.1',8000,timeout=5)
        c.request('POST','/v1/inspections/session')
        if c.getresponse().status!=400:raise RuntimeError('Session probe failed')
        manifest={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (conf,jobs,drop,module,schema)}
        manifest['site']=str(conf)
        (backup/'applied.json').write_text(json.dumps(manifest))
        print('Service ready. Verify public HTTPS with smoke98.py')
    except BaseException:
        shutil.copy2(backup/'jobs.py',jobs)
        shutil.copy2(backup/'nginx.conf',conf)
        drop.unlink(missing_ok=True)
        module.unlink(missing_ok=True)
        schema.unlink(missing_ok=True)
        restart()
        raise

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--rollback':
        rollback(sys.argv[2])
        sys.exit(0)
    require(len(sys.argv) in (2,3) and (len(sys.argv)==2 or sys.argv[2]=='--apply'),'install98.py ACTIVE_NGINX_SITE [--apply]')
    apply(sys.argv[1],len(sys.argv)==3)

