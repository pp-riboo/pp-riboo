"""One-time registration over pinned SSH direct-tcpip, end-to-end RDS TLS."""
import contextlib
import json
from pathlib import Path
import re
import socket
import ssl
import subprocess
import sys
import pymysql
import service
import publish

host=sys.argv[1]
assert re.fullmatch(r'example-riboo-db\.[a-z0-9]+\.ap-northeast-2\.rds\.amazonaws\.com',host)
keydir=Path.home()/".ssh"
master=keydir/"example-riboo-rds.txt"
assert master.stat().st_mode & 0o777 == 0o600
ssh=['ssh','-T','-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','ConnectTimeout=10',
     '-o','ForwardAgent=no','-o','StrictHostKeyChecking=yes','-o','HostKeyAlgorithms=ssh-ed25519',
     '-o','UserKnownHostsFile='+str(keydir/'example-riboo-known_hosts'),'-i',str(keydir/'example-riboo-seoul.pem')]
ec2='ubuntu@192.0.2.10'
def remote(command,script=None):
    return subprocess.run(ssh+[ec2,command],input=script,text=True,stdout=subprocess.PIPE,check=True,timeout=45).stdout
ctx=ssl.create_default_context(cadata=remote("sudo -n cat /etc/riboo-pilot/seoul.pem"))
@contextlib.contextmanager
def connect(cfg,user='riboo_guide',password=None,*,database='riboo'):
    client,pipe=socket.socketpair()
    tunnel=subprocess.Popen(ssh+['-W',host+':3306',ec2],stdin=pipe,stdout=pipe)
    pipe.close()
    try:
        client.settimeout(15)
        with pymysql.connect(host=host,user=user,password=cfg["password"] if password is None else password,
                             database=database,charset='utf8mb4',ssl=ctx,read_timeout=12,write_timeout=12,
                             defer_connect=True) as con:
            con.connect(sock=client)
            with con.cursor() as cur:
                cur.execute("SHOW SESSION STATUS LIKE 'Ssl_cipher'")
                if not cur.fetchone()[1]: raise RuntimeError("TLS missing")
            yield con
    finally:
        client.close()
        try: tunnel.wait(timeout=2)
        except subprocess.TimeoutExpired:
            tunnel.terminate()
            tunnel.wait(timeout=4)
admin=master.read_text().strip()
with connect({},'riboo_admin',admin) as con, con.cursor() as cur:
    cur.execute("SELECT DATABASE(), VERSION(), @@port")
    print('Verified TLS',cur.fetchone(), flush=True)
    cur.execute("SHOW TABLES")
    if any(r[0] != 'riboo_guide_pilot' for r in cur.fetchall()):
        raise RuntimeError('Unexpected schema')
    cur.execute("SELECT COUNT(*) FROM mysql.user WHERE User='riboo_guide'")
    if cur.fetchone()[0] and remote('sudo -n test -f /etc/riboo-pilot/config.pending && echo pending || echo no').strip()!='pending':
        raise RuntimeError('Unexpected existing user')
if '--check' in sys.argv:
    sys.exit(0)
remotePython='cd /opt/riboo-pilot && sudo -n .venv/bin/python -B - '
pending=remote(remotePython+host, """import sys,os,secrets,grp,json
from service import CONFIG,settings,storage,fetch
assert not CONFIG.exists()
p=CONFIG.with_suffix('.pending')
if not p.exists():
    cfg=settings(dict(host=sys.argv[1],owner='000000000000',bucket='example-riboo-guides',
                      api_key=secrets.token_urlsafe(40),password=secrets.token_urlsafe(32)+'aA1!'))
    fetch(*storage(cfg))
    os.umask(0o077)
    with p.open('x') as out:
        json.dump(cfg,out)
cfg=settings(json.loads(p.read_text()))
assert cfg['host']==sys.argv[1]
print(json.dumps({'password':cfg['password']}))
""")
cfg=json.loads(pending)
records=service.rows(service.validate(Path('guide-library.json').read_bytes()))
publish.db=connect
publish.provision(cfg,records,'riboo_admin',admin)
del admin
with connect(cfg) as con, con.cursor() as cur:
    cur.execute("SELECT product, ordinal_no, step_id FROM riboo_guide_pilot WHERE digest=%s",(service.DIGEST,))
    assert sorted(cur.fetchall())==sorted(records)
    cur.execute("SHOW GRANTS")
    grants=[r[0] for r in cur.fetchall()]
    assert len(grants)==2 and all(g.startswith(('GRANT SELECT ON','GRANT USAGE ON')) for g in grants)
    try:
        cur.execute("DELETE FROM riboo_guide_pilot WHERE 1=0")
    except pymysql.MySQLError as err:
        if err.args[0]!=1142: raise
    else:
        raise RuntimeError('Unexpected write access')
    print('123 rows match. SELECT only, DELETE denied.',flush=True)
print(remote(remotePython+host, """import os,grp,sys,json
from service import CONFIG,settings
p=CONFIG.with_suffix('.pending')
assert not CONFIG.exists() and settings(json.loads(p.read_text()))['host']==sys.argv[1]
os.chown(p,0,grp.getgrnam('riboo-pilot').gr_gid)
p.chmod(0o640)
p.rename(CONFIG)
print('Service credentials installed')
""").strip())
