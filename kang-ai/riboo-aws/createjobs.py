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
import secrets,hashlib,os
os.umask(0o077)
def token(name):
    f=keydir/('riboo-v5-'+name)
    if not f.exists():
        with f.open('x') as out:out.write(secrets.token_urlsafe(36))
    return hashlib.sha256(f.read_bytes()).hexdigest()
cfg=dict(host=host,clients=[token("device")],worker=token("worker"),password=secrets.token_urlsafe(30)+'7!bX')
with connect({},'riboo_admin',master.read_text().strip()) as con,con.cursor() as cur:
    cur.execute(Path('inspections/schema.sql').read_text())
    cur.execute("CREATE USER 'riboo_jobs'@'%%' IDENTIFIED BY %s REQUIRE SSL",(cfg['password'],))
    cur.execute("GRANT SELECT,INSERT,UPDATE,DELETE ON riboo.v5_jobs TO 'riboo_jobs'@'%'")
remote("""sudo -n python3 -c 'import sys,os,grp
os.umask(0o077)
p="/etc/riboo-pilot/jobs.json"
with open(p,"x") as f:f.write(sys.stdin.read())
os.chown(p,0,grp.getgrnam("riboo-pilot").gr_gid)
os.chmod(p,0o640)'""",json.dumps(cfg))
print("jobs table, limited role and token hashes installed")
