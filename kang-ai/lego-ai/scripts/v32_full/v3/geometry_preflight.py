"""V3 preflight: shared indexes, content digest cache, progress and bounded reads.
Legacy geometry_fingerprint serialization is deliberately unchanged.
"""
import hashlib
import json
from pathlib import Path
import re
import os
import signal
import tempfile
import time
import threading


def key(s): return s.strip().replace('\\','/').lower()


def _stamp(p):
    s=p.stat()
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]


def _refs(raw):
    refs=[]
    for line in raw.decode('utf-8-sig',errors='replace').splitlines():
        t=line.strip().split(maxsplit=14)
        if t and t[0]=='1' and len(t)==15: refs.append(t[14])
    return refs


class LibrarySession:
    """One session per CLI invocation. Libraries must not be edited during a run."""
    def __init__(self,ldraw,shadow,cache_dir=None,strict=False,read_timeout=180,verbose=True):
        self.ldraw=Path(ldraw).resolve(); self.shadow=Path(shadow).resolve()
        self.strict=strict; self.read_timeout=read_timeout; self.verbose=verbose
        self.entries={}; self.dirty=0; self.hits=0; self.reads=0
        self.geo=None; self.snap=None; self.shadow_hashes=None; self.color_hash=None
        self.verified=set(); self.cache_path=None
        self.roots=[str(self.ldraw),str(self.shadow)]
        if cache_dir is not None:
            token=hashlib.sha256(json.dumps(self.roots).encode()).hexdigest()[:24]
            self.cache_path=Path(cache_dir)/(token+'.json')
            if self.cache_path.is_file() and not strict:
                try:
                    obj=json.loads(self.cache_path.read_text(encoding='utf-8'))
                    if obj.get('version')==1 and obj.get('roots')==self.roots and isinstance(obj.get('entries'),dict):
                        self.entries=obj['entries']
                except (OSError,ValueError,TypeError):
                    self.log('[PREFLIGHT] Unreadable cache; rebuilding')
        self.log(f'[PREFLIGHT] cache entries={len(self.entries)} | strict={strict}')

    def log(self,msg):
        if self.verbose: print(msg,flush=True)

    def flush(self):
        if self.cache_path is None or not self.dirty: return
        self.cache_path.parent.mkdir(parents=True,exist_ok=True)
        tmp=None
        try:
            with tempfile.NamedTemporaryFile(mode='w',dir=self.cache_path.parent,encoding='utf-8',delete=False) as f:
                tmp=Path(f.name)
                json.dump({'version':1,'roots':self.roots,'entries':self.entries},f,separators=(',',':'))
            tmp.replace(self.cache_path); self.dirty=0
        finally:
            if tmp is not None: tmp.unlink(missing_ok=True)

    def _read(self,p):
        # One-shot POSIX alarm: warn after 5s, then enforce the configured timeout.
        # No thread per DAT file. Main-thread CLI on macOS/Linux is the supported path.
        can_alarm=(threading.current_thread() is threading.main_thread()
                   and hasattr(signal,'setitimer') and signal.getitimer(signal.ITIMER_REAL)==(0.0,0.0))
        old=None
        started=time.monotonic()
        warned=False
        def on_alarm(signum,frame):
            nonlocal warned
            elapsed=time.monotonic()-started
            if self.read_timeout>0 and (elapsed>=self.read_timeout-0.01 or not self.verbose or warned):
                raise TimeoutError(f'Preflight file read exceeded {self.read_timeout}s: {p}')
            warned=True
            self.log(f'[PREFLIGHT SLOW READ] {p}')
            if self.read_timeout>0:
                signal.setitimer(signal.ITIMER_REAL,max(0.001,self.read_timeout-elapsed))
        use_alarm=can_alarm and (self.verbose or self.read_timeout>0)
        try:
            if use_alarm:
                old=signal.signal(signal.SIGALRM,on_alarm)
                first=min(5,self.read_timeout) if self.verbose and self.read_timeout>0 else (5 if self.verbose else self.read_timeout)
                signal.setitimer(signal.ITIMER_REAL,first)
            return p.read_bytes()
        finally:
            if use_alarm:
                signal.setitimer(signal.ITIMER_REAL,0)
                signal.signal(signal.SIGALRM,old)

    def record(self,kind,k,p,with_refs=False):
        cache_key=kind+'/'+k; stamp=_stamp(p); row=self.entries.get(cache_key)
        if (isinstance(row,dict) and row.get('stamp')==stamp and
            isinstance(row.get('sha256'),str) and re.fullmatch('[0-9a-f]{64}',row['sha256']) and
            (not with_refs or (isinstance(row.get('refs'),list) and all(isinstance(x,str) for x in row['refs']))) and
            (not self.strict or cache_key in self.verified)):
            self.hits+=1; return row
        # macOS/File Provider can update metadata during the first materializing read.
        # Only cache a complete read bracketed by identical stat stamps. A retry is
        # allowed for metadata churn, not for actual differing full-length bytes.
        previous_digest=None
        fields=('dev','ino','size','mtime_ns','ctime_ns')
        for attempt in range(4):
            if attempt:
                time.sleep(0.05*2**(attempt-1))
                stamp=_stamp(p)
            raw=self._read(p)
            after=_stamp(p)
            complete=len(raw)==stamp[2]==after[2]
            if complete:
                current_digest=hashlib.sha256(raw).hexdigest()
                if previous_digest is not None and current_digest!=previous_digest:
                    raise RuntimeError(f'Library content changed between reads: {p}')
                previous_digest=current_digest
            if stamp==after and complete:
                break
            changed=','.join(f for f,a,b in zip(fields,stamp,after) if a!=b) or 'read_length'
            self.log(f'[PREFLIGHT RETRY] {p} | attempt={attempt+1}/4 | changed={changed}')
        else:
            raise RuntimeError(f'Library file changed while reading after 4 attempts: {p}')
        row={'stamp':stamp,'sha256':hashlib.sha256(raw).hexdigest()}
        if with_refs: row['refs']=_refs(raw)
        self.entries[cache_key]=row; self.verified.add(cache_key); self.reads+=1; self.dirty+=1
        if self.dirty>=500: self.flush()
        return row

    def index(self,root):
        result={}; start=time.monotonic()
        for p in root.rglob('*'):
            if p.suffix.lower()=='.dat' and p.is_file():
                k=key(str(p.relative_to(root)))
                if k in result and result[k]!=p: raise RuntimeError(f'Duplicate normalized library path: {p}')
                result[k]=p
                if len(result)%5000==0: self.log(f'[PREFLIGHT INDEX] {root.name}: {len(result)} DAT files')
        self.log(f'[PREFLIGHT INDEX] {root}: {len(result)} files ({time.monotonic()-start:.1f}s)')
        return result

    def prepare(self):
        if self.geo is None or self.snap is None:
            for p in (self.ldraw/'parts',self.ldraw/'p',self.shadow/'parts'):
                if not p.is_dir(): raise FileNotFoundError(p)
            if not (self.ldraw/'LDConfig.ldr').is_file(): raise FileNotFoundError(self.ldraw/'LDConfig.ldr')
            self.log('[PREFLIGHT] Indexing LDraw and Shadow libraries')
            self.geo=self.index(self.ldraw); self.snap=self.index(self.shadow)
        if self.shadow_hashes is None:
            start=time.monotonic(); hashes={}; n=len(self.snap)
            self.log(f'[PREFLIGHT] Fingerprinting {n} Shadow DAT files (once per run)')
            for i,(k,p) in enumerate(sorted(self.snap.items()),1):
                hashes[k]=self.record('shadow',k,p)['sha256']
                if i%500==0 or i==n:
                    self.log(f'[PREFLIGHT SHADOW] {i}/{n} | elapsed={time.monotonic()-start:.1f}s')
            self.shadow_hashes=hashes
        if self.color_hash is None:
            self.color_hash=self.record('geo','LDConfig.ldr',self.ldraw/'LDConfig.ldr')['sha256']


def check_library(mpd,parts,ldraw,shadow,session=None):
    # Standalone calls retain strict, fresh-check behavior for compatibility.
    session=session or LibrarySession(ldraw,shadow,strict=True,verbose=False)
    if session.roots!=[str(Path(ldraw).resolve()),str(Path(shadow).resolve())]:
        raise ValueError('Library session roots mismatch')
    start=time.monotonic(); hits0=session.hits; reads0=session.reads
    try:
        session.prepare(); geo=session.geo; snap=session.snap
        embedded={}; current=None
        for line in Path(mpd).read_text(encoding='utf-8-sig').splitlines():
            m=re.fullmatch(r'0\s+FILE\s+(.+)',line.strip(),re.I)
            if m:
                name=key(m[1]); current='embedded/'+name if name.endswith('.dat') else None
                if current: embedded[current]=[]
            elif line.strip().upper()=='0 NOFILE': current=None
            elif current is not None: embedded[current].append(line)
        def resolve(name,parent=''):
            name=key(name); folder=parent.rpartition('/')[0]
            for k in ('embedded/'+name,folder+'/'+name if folder else name,'parts/'+name,'p/'+name,name):
                if k in embedded or k in geo: return k
            return None
        hashes={}; missing=set(); cycles=set(); visiting=set()
        def visit(name,parent=''):
            k=resolve(name,parent)
            if k is None: missing.add(f'{parent or "root"}: {name}'); return
            if k in visiting: cycles.add(k); return
            if k in hashes: return
            visiting.add(k)
            if k in embedded:
                raw=('\n'.join(embedded[k])).encode(); digest=hashlib.sha256(raw).hexdigest(); refs=_refs(raw)
            else:
                row=session.record('geo',k,geo[k],with_refs=True); digest=row['sha256']; refs=row['refs']
            for ref in refs: visit(ref,k)
            visiting.remove(k); hashes[k]=digest
        unique=sorted({key(p['part_id']) for p in parts})
        session.log(f'[PREFLIGHT] Checking geometry: {len(unique)} unique part types | {mpd}')
        for i,name in enumerate(unique,1):
            visit(name)
            if i%20==0 or i==len(unique): session.log(f'[PREFLIGHT GEOMETRY] {i}/{len(unique)} types | {len(hashes)} dependencies')
        direct=[n for n in unique if any(k in snap for k in (n,'parts/'+n,'p/'+n))]
        hashes['LDConfig.ldr']=session.color_hash
        fingerprint=hashlib.sha256(json.dumps({'geometry':hashes,'shadow':session.shadow_hashes},sort_keys=True).encode()).hexdigest()
        return {'status':'PASS' if not missing and not cycles else 'FAIL','unique_part_types':len(unique),
                'direct_shadow_hits':len(direct),'direct_shadow_missing':sorted(set(unique)-set(direct)),
                'geometry_files_checked':len(hashes),'missing_geometry':sorted(missing),'cycles':sorted(cycles),
                'geometry_fingerprint':fingerprint,'note':'Direct Shadow hits are not parsed support. Physical validity and ImportLDraw conversion remain untested.',
                'cache_hits':session.hits-hits0,'content_reads':session.reads-reads0,'strict_rehash':session.strict,
                'elapsed_seconds':round(time.monotonic()-start,3)}
    finally:
        session.flush()
