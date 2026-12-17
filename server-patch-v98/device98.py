"""Anonymous pilot. Requires a loopback-only backend behind trusted nginx."""
import hashlib
import ipaddress
import secrets
import sqlite3
import time
from contextlib import contextmanager, closing
from fastapi import HTTPException, Request, Response

DB = '/var/lib/riboo-auth98/auth.sqlite'
TTL = 7200
LIFE = 30*86400

def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()

@contextmanager
def db():
    with closing(sqlite3.connect(DB, timeout=3)) as c, c:
        c.execute('BEGIN IMMEDIATE')
        yield c

def init():
    with db() as c:
        from pathlib import Path
        schema = Path(__file__).with_name('auth98.sql').read_text(encoding='utf8')
        for statement in schema.split(';'):
            if statement.strip():
                c.execute(statement)
        if not c.execute('SELECT 1 FROM config').fetchone():
            c.execute('INSERT INTO config VALUES (?)',(secrets.token_hex(32),))

def limit(c,bucket,n,period,now):
    c.execute('INSERT INTO rates VALUES (?,1,?) ON CONFLICT(bucket) DO UPDATE SET count=CASE WHEN expiry<=? THEN 1 ELSE count+1 END, expiry=CASE WHEN expiry<=? THEN excluded.expiry ELSE expiry END',(bucket,now+period,now,now))
    if c.execute('SELECT count FROM rates WHERE bucket=?',(bucket,)).fetchone()[0]>n:
        raise HTTPException(429,'Slow down')

def network(c,request):
    try:
        ip=ipaddress.ip_address(request.headers.get('x-forwarded-for',''))
    except ValueError:
        raise HTTPException(503,'Trusted proxy required')
    salt=c.execute('SELECT salt FROM config').fetchone()[0]
    return digest(salt+str(ipaddress.ip_network((ip,64 if ip.version==6 else 32),strict=False)))

def issue(request: Request,response: Response):
    if request.headers.get('x-riboo-client')!='android-98':
        raise HTTPException(400,'Unknown protocol')
    auth=request.headers.get('authorization','')
    response.headers['Cache-Control']='no-store'
    now=int(time.time())
    refresh=''
    with db() as c:
        peer=network(c,request)
        limit(c,'login',300,60,now)
        limit(c,'login:'+peer,100,60,now)
        for table in ('sessions','rates','devices'):
            c.execute('DELETE FROM '+table+' WHERE expiry<=?',(now,))
        if auth:
            if not auth.startswith('Bearer r98_'):
                raise HTTPException(401,'Unauthorized')
            owner=digest(auth[7:])
            row=c.execute('SELECT blocked FROM devices WHERE id=?',(owner,)).fetchone()
            if not row:
                raise HTTPException(401,'Expired')
            if row[0]:
                raise HTTPException(403,'Blocked')
            limit(c,'renew:'+owner,30,60,now)
            c.execute('UPDATE devices SET expiry=? WHERE id=?',(now+LIFE,owner))
        else:
            limit(c,'new',180,3600,now)
            limit(c,'new:'+peer,30,3600,now)
            refresh='r98_'+secrets.token_urlsafe(32)
            owner=digest(refresh)
            c.execute('INSERT INTO devices(id,expiry) VALUES(?,?)',(owner,now+LIFE))
        token='a98_'+secrets.token_urlsafe(32)
        c.execute('INSERT INTO sessions VALUES(?,?,?)',(digest(token),owner,now+TTL))
    return dict(access=token,refresh=refresh,ttl=TTL)

def verify(token,request):
    now=int(time.time())
    with db() as c:
        row=c.execute('SELECT d.id,d.blocked FROM sessions s JOIN devices d ON s.owner=d.id WHERE s.token=? AND s.expiry>? AND d.expiry>?',(digest(token),now,now)).fetchone()
        if not row:
            raise HTTPException(401,'Expired')
        owner,blocked=row
        if blocked:
            raise HTTPException(403,'Blocked')
        if request.method=='POST':
            limit(c,'upload:'+owner,6,60,now)
            limit(c,'photos:'+network(c,request),25,60,now)
            limit(c,'photos',40,60,now)
            limit(c,'hour',300,3600,now)
        else:
            limit(c,'read:'+owner,120,60,now)
    return owner

def attach(app):
    init()
    app.post('/v1/inspections/session')(issue)

