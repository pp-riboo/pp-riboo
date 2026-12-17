"""Riboo V5 queue. Run with uvicorn jobs:production --factory."""
import base64
import hashlib
import io
import json
import secrets
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import pymysql
from fastapi import Depends, Header, HTTPException, Request, Response
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

import service
import device98

CFG = json.loads(Path('/etc/riboo-pilot/jobs.json').read_text())
ROOT = Path('/var/lib/riboo-jobs')
MAX = 8 * 1024 * 1024
gate = threading.BoundedSemaphore(1)


@contextmanager
def transaction():
    with service.db(CFG, 'riboo_jobs') as conn, conn.cursor(pymysql.cursors.DictCursor) as cur:
        yield cur
        conn.commit()


def authenticate(worker=False):
    def check(request: Request, authorization: str = Header(default='')):
        prefix, _, key = authorization.partition(' ')
        if not worker and prefix == 'Bearer' and key.startswith('a98_'):
            return device98.verify(key,request)
        digest = hashlib.sha256(key.encode()).hexdigest()
        allowed = [CFG['worker']] if worker else CFG['clients']
        if prefix != 'Bearer' or not any(secrets.compare_digest(digest, v) for v in allowed):
            raise HTTPException(401, 'Unauthorized')
        return digest
    return check


device = Depends(authenticate())
worker = Depends(authenticate(True))


def image_bytes(raw, media):
    try:
        with Image.open(io.BytesIO(raw), formats=['JPEG','PNG']) as photo:
            if (photo.format != media or photo.width * photo.height > 20000000
                    or min(photo.size) < 32 or getattr(photo,'is_animated',False)):
                raise ValueError()
            photo.draft('RGB',(2048,2048))
            photo.thumbnail((3072,3072))
            clean = ImageOps.exif_transpose(photo).convert('RGB')
            clean.info.clear()
            out = io.BytesIO()
            clean.save(out, format='JPEG', quality=94)
            return out.getvalue()
    except (ValueError,OSError,Image.DecompressionBombError,SyntaxError):
        raise HTTPException(422, 'Invalid image or dimensions')


def submit(owner, product, step, raw, media):
    data = image_bytes(raw, media)
    job = secrets.token_hex(16)
    now = int(time.time())
    path = ROOT/job
    try:
        with transaction() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM v5_jobs WHERE status IN ('queued','running') AND expires>%s",(now,))
            if cur.fetchone()['n'] >= 20:
                raise HTTPException(429,'Queue full')
            with path.open('xb') as f:
                f.write(data)
            cur.execute("""INSERT INTO v5_jobs (id,owner_hash,product,step_id,status,created,expires)
                           VALUES(%s,%s,%s,%s,'queued',%s,%s)""",(job,owner,product,step,now,now+900))
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return dict(id=job,status='queued',expires=now+900)


class Result(BaseModel):
    lease: str = Field(pattern='^[0-9a-f]{32}$')
    verdict: Literal['normal','error','retake','unavailable']
    confidence: float | None = Field(None,ge=0,le=1)


def cleanup():
    now = int(time.time())
    with transaction() as cur:
        cur.execute("""SELECT id FROM v5_jobs WHERE status IN ('queued','running')
                       AND (expires<=%s OR (attempts>=3 AND lease_end<=%s)) FOR UPDATE""",(now,now))
        stale = [row['id'] for row in cur.fetchall()]
        for job in stale:
            cur.execute("UPDATE v5_jobs SET status='expired',lease=NULL WHERE id=%s",(job,))
        cur.execute("DELETE FROM v5_jobs WHERE created<%s",(now-86400,))
    for job in stale:
        (ROOT/job).unlink(missing_ok=True)


def sweep():
    # Also remove orphans if the database is temporarily unavailable.
    for path in ROOT.iterdir():
        try:
            if path.stat().st_mtime < time.time()-900:
                path.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
    cleanup()


def production():
    app = service.production()
    device98.attach(app)
    app.state.mode = "guides-and-inspection-queue"
    steps = {(p,s) for p,_,s in service.rows(service.validate(Path('guide-library.json').read_bytes()))}
    cleanup()

    @app.post('/v1/inspections',status_code=202)
    async def create(request: Request, product: str, step: str, owner=device):
        if (product,step) not in steps:
            raise HTTPException(422,'Unknown product or step')
        media = {'image/jpeg':'JPEG','image/png':'PNG'}.get(request.headers.get('content-type','').split(';')[0])
        if not media:
            raise HTTPException(415,'JPEG or PNG required')
        if not gate.acquire(blocking=False):
            raise HTTPException(429,'Upload busy')
        try:
            raw = bytearray()
            async for block in request.stream():
                if len(raw)+len(block)>MAX:
                    raise HTTPException(413,'Max 8 MiB')
                raw.extend(block)
            return await run_in_threadpool(submit,owner,product,step,raw,media)
        finally:
            gate.release()

    @app.get('/v1/inspections/{job}')
    def status(job: str, owner=device):
        with transaction() as cur:
            cur.execute("""SELECT id,product,step_id,status,expires,verdict,confidence FROM v5_jobs
                           WHERE id=%s AND owner_hash=%s""",(job,owner))
            row=cur.fetchone()
        if not row:
            raise HTTPException(404,'Unknown job')
        if row['status'] in ('queued','running') and row['expires']<=time.time():
            row['status']='expired'
        row.update(automatic_advance=False,validated=False)
        return row

    @app.post('/v1/worker/claim')
    def claim(auth=worker, product: Literal['31146'] | None = None, check: bool = False):
        if check:
            return dict(protocol='riboo-r3-v1', product=product, stages=sum(p==product for p,_ in steps))
        now=int(time.time())
        with transaction() as cur:
            cur.execute("""SELECT id,product,step_id,expires FROM v5_jobs WHERE expires>%s
                        AND (%s IS NULL OR product=%s) AND attempts<3 AND (status='queued' OR (status='running' AND lease_end<=%s))
                        ORDER BY created LIMIT 1 FOR UPDATE SKIP LOCKED""",(now,product,product,now))
            row=cur.fetchone()
            if not row:
                return Response(status_code=204)
            path=ROOT/row['id']
            try:
                photo=path.read_bytes()
            except FileNotFoundError:
                cur.execute("UPDATE v5_jobs SET status='expired' WHERE id=%s",(row['id'],))
                return Response(status_code=204)
            lease=secrets.token_hex(16)
            cur.execute("""UPDATE v5_jobs SET status='running',attempts=attempts+1,lease=%s,
                        lease_end=%s WHERE id=%s""",(lease,now+240,row['id']))
        return dict(**row,lease=lease,image=base64.b64encode(photo).decode('ascii'))

    @app.post('/v1/worker/{job}/result')
    def complete(job: str, result: Result, auth=worker):
        now=int(time.time())
        state='unavailable' if result.verdict=='unavailable' else 'done'
        with transaction() as cur:
            cur.execute("""UPDATE v5_jobs SET status=%s,verdict=%s,confidence=%s,lease=NULL
                        WHERE id=%s AND status='running' AND lease=%s AND expires>%s AND lease_end>%s""",
                        (state,result.verdict,result.confidence if result.verdict in ('normal','error') else None,job,result.lease,now,now))
            if not cur.rowcount:
                raise HTTPException(409,'Invalid or expired lease')
        (ROOT/job).unlink(missing_ok=True)
        return dict(status=state)
    return app


if __name__=='__main__':
    sweep()
