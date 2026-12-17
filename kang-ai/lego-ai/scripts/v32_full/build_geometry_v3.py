#!/usr/bin/env python3
"""Execute V3 geometry plan; no rendering. Original V2 sources are untouched."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
GEO = Path(__file__).resolve().parent / 'v3' / 'geometry'
STAGES = ('parts', 'preflight', 'snaps', 'connectivity', 'errors', 'convert')
TYPES = ('missing', 'wrong_position', 'wrong_rotation')
LEGACY_RUNNER_SHA = '888cfeff453e0b52e42d62a0e2b76f083abc2115dc8332217922b9521c1d612a'
LEGACY_PREFLIGHT_SHA = '1bbdb699775d4b2d3ca7762be4fbd8f837f0c72ab3d39e26a3b29db805496cef'
PRE_FIX_RUNNER_SHA = '010f183ca810ec03cbd38cb69c63017940f3cc0d32751616667304d603b96b9a'
PRE_FIX_GENERATOR_SHA = 'c44a140c4f7a88cae34bc183e0671773ec3fdb8f392f293a6ffc77305d416761'
PRE_FIX_MATCH_SHA = '6df5bc36174cf2c3bcb59c4e4a74d3e71e3f7f1976f4d649086730c8fdfc772d'
PRE_RETRY_RUNNER_SHA = '5806182226268c47d3303ef14c8f4073c1d51301525346e07586bc508394477a'
PRE_RETRY_PREFLIGHT_SHA = '234aeba3e72e760b41d14ea1a9b26a9327ea5d9081ba8296c4e939a1218c2582'
PRE_ROUNDING_RUNNER_SHA = '21901bc61533cc30715f17d421a2f632f12352a772ecf9b023bb399ada1ff717'
PRE_ROUNDING_MATCH_SHA = '564a953bc7421e02b2c21b18ea12399342052580903707ca4a7c1d802af5b284'
PRE_ROUNDING_COMPOUND_SHA = '2738905867ba6899ea4b8273af7a1a39ebf736eb2fb520bc598c085049e77299'
PRE_POSITION_RUNNER_SHA = 'b4cb88266485cf9f558babe9ac08f1f71e94b47bf3268d83201601bac444ea94'
PRE_POSITION_RUNNER_UNCORRECTED_SHA = '255654da6c340ce26ed0ef4ed8346bc892f148c683051c4b750adecf4c5dffe7'
PRE_POSITION_MATCH_SHA = 'ac0d8852d17743b6dbbffcad8b9e09b76af870028b1d30e231f808c6251ed17a'
PRE_POSITION_COMPOUND_SHA = '53a54ff1a26e5d36e180c8edaf172030db57029901e61ea5e130a25192a4d420'
MAC_BLENDER = '~/blender/blender-4.2.1-macos-arm64/Blender.app/Contents/MacOS/Blender'

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def write(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=p.parent, encoding='utf-8', delete=False) as f:
        tmp = Path(f.name)
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')
    try: tmp.replace(p)
    finally: tmp.unlink(missing_ok=True)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def ident(s):
    require(isinstance(s,str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',s), f'Invalid ID: {s}')
    return s

def key(s): return s.strip().replace('\\','/').lower()

def source_blocks(path):
    blocks={}; current=None
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        m=re.fullmatch(r'0\s+FILE\s+(.+)',line.strip(),re.I)
        if m:
            current=key(m[1]); require(current not in blocks, f'Duplicate FILE {current}')
            blocks[current]=[]
        elif line.strip().upper()=='0 NOFILE': current=None
        elif current is not None: blocks[current].append(line)
    return blocks

def step_count(source,target):
    blocks=source_blocks(source); lines=blocks[key(target)]
    n=0; pending=False
    for line in lines:
        if re.match(r'^0\s+(STEP|ROTSTEP)(\s|$)',line.strip(),re.I):
            n+=pending; pending=False
        elif re.match(r'^1\s',line.strip()): pending=True
        elif re.match(r'^[2-5]\s',line.strip()):
            raise RuntimeError('Direct geometry in assembly is not supported by the part-instance pipeline')
    return n+pending

def validate_parts(parts, filename):
    ids=set()
    for p in parts:
        i=p['instance_id']; require(i not in ids,f'Duplicate instance: {filename} {i}'); ids.add(i)
        require(p['part_id'].endswith('.dat'),f'Unsupported part ref: {p["part_id"]}')
        matrix=p['matrix']; pos=p['position']
        require(len(pos)==3 and len(matrix)==3 and all(len(r)==3 for r in matrix),f'Bad transform: {i}')
        require(all(math.isfinite(x) for x in pos+[v for row in matrix for v in row]),f'Nonfinite transform: {i}')
    require(bool(parts), f'Empty parts: {filename}')
    return {p['instance_id']:p for p in parts}

class Assembly:
    def __init__(self,args,plan,jobs):
        self.a=args; self.jobs=sorted(jobs,key=lambda j:j['step']); j=self.jobs[0]
        self.product=ident(j['product_id']); self.assembly=ident(j['assembly_id'])
        self.uid=f'{self.product}/{self.assembly}'; self.profile=ident(plan['profile']['profile_id'])
        filename=j['source_file']; require(Path(filename).name==filename,'Invalid source filename')
        self.source=(args.input_dir/filename).resolve()
        require(self.source.is_file() and sha(self.source)==j['source_sha256'],f'Source missing/changed: {self.source}')
        self.total=step_count(self.source,j['target']); self.selected=[x['step'] for x in self.jobs]
        require(len(set(self.selected))==len(self.selected) and all(1<=s<=self.total for s in self.selected),'Bad selected steps')
        for x in self.jobs:
            require(x['source_sha256']==j['source_sha256'] and x['source_file']==filename and x['target']==j['target'],'Inconsistent plan jobs')
            require(x['stage_id']==f'{self.uid}/step_{x["step"]:03d}','Bad stage ID')
            require(set(x['error_budget'])==set(TYPES) and all(type(n) is int and n>=0 for n in x['error_budget'].values()),'Invalid error budget')
        self.work=(args.runs_dir/self.profile/self.product/self.assembly).resolve()
        require(self.work.is_relative_to(args.runs_dir),'Unsafe workspace')
        self.config=self.work/'geometry_config.json'; self.state_path=self.work/'geometry_state.json'
        self.normal=self.work/'models'/'normal'/self.assembly
        self.errors=self.work/'models'/'errors_v4'/self.assembly
        self.blends=self.work/'models'/'blend_42'; self.logs=self.work/'logs'
        self.cfg={'schema_version':1,'workspace':str(self.work),'product_id':self.product,'assembly_id':self.assembly,
                  'target':j['target'],'total_steps':self.total,'selected_steps':self.selected,
                  'error_budgets':{str(x['step']):x['error_budget'] for x in self.jobs},
                  'geometry_seeds':{str(x['step']):x['geometry_seed'] for x in self.jobs},
                  'ldraw':str(args.ldraw),'shadow':str(args.shadow)}
        self.signature={'plan_sha256':plan['plan_sha256'],'source_sha256':j['source_sha256'],
                        'config':self.cfg,'max_move':args.max_move,'blender':str(args.blender),
                        'python':sys.executable,'addon_sha256':os.environ.get('LEGO_FULL_ADDON_SHA256'),'code':{p.name:sha(p) for p in sorted(GEO.glob('*.py'))},
                        'runner_sha256':sha(__file__), 'preflight_sha256':sha(GEO.parent/'geometry_preflight.py')}
        self.env={**os.environ,'LEGO_V3_GEOMETRY_CONFIG':str(self.config),'PYTHONUNBUFFERED':'1','PYTHONHASHSEED':'0'}

    def paths(self,stage,s):
        suffix={'parts':('parsed_parts',''),'snaps':('parsed_snaps','_snaps'),
                'connectivity':('connectivity','_connections'),'collision':('collision','_collision')}[stage]
        return self.work/'assets'/suffix[0]/f'{self.assembly}_step_{s:03d}{suffix[1]}.json'

    def run_cmd(self,name,cmd):
        log=self.logs/(name+'.log'); log.parent.mkdir(parents=True,exist_ok=True)
        print(f'[RUN] {self.uid} {name} | {log}',flush=True)
        with log.open('a',encoding='utf-8') as f:
            f.write('\n$ '+repr(list(map(str,cmd)))+'\n'); f.flush()
            proc=subprocess.Popen(list(map(str,cmd)),cwd=self.work,env=self.env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            try: code=proc.wait()
            except KeyboardInterrupt:
                try: os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError: pass
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL); proc.wait()
                raise
        if code:
            print('\n'.join(log.read_text(encoding='utf-8',errors='replace').splitlines()[-25:]),file=sys.stderr)
            raise RuntimeError(f'{name}: exit {code}; log {log}')

    def python(self,name,script,*args): self.run_cmd(name,[sys.executable,'-u',GEO/script,*args])
    def blender(self,name,script,*args,base=None):
        self.run_cmd(name,[self.a.blender,'-b',*([base] if base else []),'--python-exit-code','1','--python',GEO/script,'--',*args])

    def fingerprints(self,paths):
        result={}
        for p in paths:
            require(p.is_file() and p.stat().st_size>0,f'Missing output: {p}')
            result[str(p.relative_to(self.work))]=sha(p)
        return result

    def task(self,name,action,outputs):
        done=self.state['done']
        if name in done:
            require(self.fingerprints(outputs())==done[name],f'Completed output changed: {name}; use new plan/profile or restore files')
            print(f'[SKIP] {self.uid} {name}',flush=True); return
        action()
        done[name]=self.fingerprints(outputs()); write(self.state_path,self.state)
        print(f'[PASS] {self.uid} {name}',flush=True)

    def prepare(self):
        if self.state_path.exists():
            self.state=read(self.state_path)
            old=self.state['signature']
            previous_code=dict(self.signature['code'])
            previous_code.pop('compound_parts.py',None)
            previous_code['generate_errors_v4.py']=PRE_FIX_GENERATOR_SHA
            previous_code['match_instances.py']=PRE_FIX_MATCH_SHA
            prior={**self.signature,'code':previous_code,'runner_sha256':PRE_FIX_RUNNER_SHA}
            legacy={**prior,'runner_sha256':LEGACY_RUNNER_SHA,'preflight_sha256':LEGACY_PREFLIGHT_SHA}
            pre_rounding_code=dict(self.signature['code'])
            if 'match_instances.py' in pre_rounding_code: pre_rounding_code['match_instances.py']=PRE_ROUNDING_MATCH_SHA
            if 'compound_parts.py' in pre_rounding_code: pre_rounding_code['compound_parts.py']=PRE_ROUNDING_COMPOUND_SHA
            rounding_prior={**self.signature,'code':pre_rounding_code,'runner_sha256':PRE_ROUNDING_RUNNER_SHA}
            retry_prior={**rounding_prior,'runner_sha256':PRE_RETRY_RUNNER_SHA,'preflight_sha256':PRE_RETRY_PREFLIGHT_SHA}
            prior_before_retry={**prior,'preflight_sha256':PRE_RETRY_PREFLIGHT_SHA}
            pre_position_code=dict(self.signature['code'])
            pre_position_code['match_instances.py']=PRE_POSITION_MATCH_SHA
            pre_position_code['compound_parts.py']=PRE_POSITION_COMPOUND_SHA
            position_prior={**self.signature,'code':pre_position_code,'runner_sha256':PRE_POSITION_RUNNER_SHA}
            position_prior_uncorrected={**position_prior,'runner_sha256':PRE_POSITION_RUNNER_UNCORRECTED_SHA}
            require(old in (self.signature,position_prior,position_prior_uncorrected,rounding_prior,retry_prior,prior,prior_before_retry,legacy),'Geometry signature changed; use a new profile or --runs-dir')
            require(read(self.config)==self.cfg and sha(self.work/'input.mpd')==self.signature['source_sha256'],'Workspace input/config modified')
            if old!=self.signature:
                for task, files in self.state['done'].items():
                    paths=[]
                    for name in files:
                        path=self.work/name
                        require(path.resolve().is_relative_to(self.work),'Unsafe recorded output path')
                        paths.append(path)
                    require(self.fingerprints(paths)==files,f'Completed output changed: {task}')
                retry_only=old==retry_prior
                rounding_only=old==rounding_prior
                position_only=old in (position_prior,position_prior_uncorrected)
                backup=self.work/('geometry_state.before_position_fix.json' if position_only else 'geometry_state.before_rounding_fix.json' if rounding_only else 'geometry_state.before_library_retry.json' if retry_only else 'geometry_state.before_geometry_fix.json')
                if not backup.exists(): write(backup,self.state)
                done=self.state['done']
                # Retry patch changes library reading only, not any generated output.
                # Old geometry-fix migrations still regenerate error states/BLENDs.
                invalid=[] if retry_only or rounding_only or position_only else [k for k in done if k.startswith('errors_') or (k.startswith('convert_') and not k.endswith('_normal'))]
                for k in invalid: del done[k]
                self.state['signature']=self.signature
                write(self.state_path,self.state)
                print(f'[MIGRATE PASS] {self.uid}: preserved {len(done)} tasks; invalidated {len(invalid)} error tasks',flush=True)
        else:
            require(not self.work.exists() or not any(self.work.iterdir()),f'Unmanaged nonempty workspace: {self.work}')
            self.work.mkdir(parents=True,exist_ok=True)
            shutil.copy2(self.source,self.work/'input.mpd'); write(self.config,self.cfg)
            self.state={'signature':self.signature,'done':{}}; write(self.state_path,self.state)

    def split_parts(self):
        normals=lambda:sorted(self.normal.glob('step_*.mpd'))
        def split():
            self.python('split','split_steps.py')
            require([p.name for p in normals()]==[f'step_{s:03d}.mpd' for s in range(1,self.total+1)],'Split step count mismatch')
        self.task('split',split,normals)
        for s in range(1,self.total+1):
            path=self.paths('parts',s)
            def parse(s=s,path=path):
                from v3.geometry.parse_parts import parse_parts
                parts=parse_parts(self.normal/f'step_{s:03d}.mpd')
                validate_parts(parts,path)
                write(path,parts)
            self.task(f'parts_{s:03d}',parse,lambda path=path:[path])
        # Essential for final-state template equivalence and stable instance IDs.
        previous={}; selected={j['step']:j for j in self.jobs}; summary=[]
        for s in range(1,self.total+1):
            parts=validate_parts(read(self.paths('parts',s)),s)
            require(all(parts.get(k)==v for k,v in previous.items()),f'Non-cumulative or unstable instance IDs at {self.uid}/{s}')
            if s in selected:
                require(len(parts)==selected[s]['expected_part_references'],f'Planner/parts mismatch: {self.uid}/{s}: {len(parts)}')
                summary.append({'step':s,'parts':len(parts),'new_parts':len(parts)-len(previous)})
            previous=parts
        write(self.work/'parts_report.json',{'status':'PASS','total_steps':self.total,'selected_steps':summary,'final_parts':len(previous),'cumulative_instances':'PASS'})
        print(f'[PARTS PASS] {self.uid}: {self.total} stages, {len(previous)} final parts, {summary}',flush=True)

    def preflight(self):
        from v3.geometry_preflight import check_library
        out=self.work/'preflight_report.json'
        # Always recheck; libraries are external mutable resources.
        print(f'[PREFLIGHT START] {self.uid}',flush=True)
        report=check_library(self.work/'input.mpd',read(self.paths('parts',self.total)),self.a.ldraw,self.a.shadow,session=self.a.library_session)
        old=self.state.get('library_fingerprint')
        if report['status']!='PASS' or (old is not None and old!=report['geometry_fingerprint']):
            failed=self.work/'preflight_failed_report.json'; write(failed,report)
            require(report['status']=='PASS',f'Preflight FAIL: {failed}; missing geometry: {report["missing_geometry"][:8]}')
            raise RuntimeError(f'Referenced geometry changed; use a new workspace: {failed}')
        write(out,report)
        self.state['library_fingerprint']=report['geometry_fingerprint']; write(self.state_path,self.state)
        print(f'[PREFLIGHT PASS] {self.uid}: {report["unique_part_types"]} types, direct shadow hits {report["direct_shadow_hits"]}, {report["geometry_files_checked"]} dependency files',flush=True)

    def analysis_stage(self,stage):
        for s in self.selected:
            path=self.paths(stage,s)
            def action(s=s,path=path):
                self.python(f'{stage}_{s:03d}',{'snaps':'parse_snaps.py','connectivity':'connectivity.py'}[stage],'--step',s)
                data=read(path); base=read(self.paths('parts',s)); ids={p['instance_id'] for p in base}
                if stage=='snaps':
                    require({p['instance_id'] for p in data}==ids and len(data)==len(base),'Snap instance mismatch')
                else:
                    require(set(data['graph'])==ids and data['product_id']==self.product and data['submodel']==self.assembly,'Connectivity metadata mismatch')
            self.task(f'{stage}_{s:03d}',action,lambda path=path:[path])
        reports=[]
        for s in self.selected:
            data=read(self.paths(stage,s))
            reports.append({'step':s,**(dict(Counter(p['snap_status'] for p in data)) if stage=='snaps' else data['summary'])})
        write(self.work/f'{stage}_report.json',reports)

    def validate_errors(self,s):
        folder=self.errors/f'step_{s:03d}'; summary=read(folder/'summary.json'); budget=self.cfg['error_budgets'][str(s)]
        require(summary['step']==s and summary['budget']==budget and summary['geometry_seed']==self.cfg['geometry_seeds'][str(s)],'Error summary config mismatch')
        labels=sorted(folder.glob('*/label.json')); models=sorted(folder.glob('*/model.mpd'))
        require({p.parent for p in labels}=={p.parent for p in models},'Error MPD/label mismatch')
        parts={p['instance_id']:p for p in read(self.paths('parts',s))}; counts=Counter()
        for path in labels:
            d=read(path); kind=d['error_type']; p=parts[d['instance_id']]
            require(kind in TYPES and d['target_step']==s and d['product_id']==self.product and d['submodel']==self.assembly,'Error label mismatch')
            require(re.fullmatch(kind+r'_\d+',path.parent.name) is not None,'Bad error directory name')
            require(d['part_id']==p['part_id'] and str(d['color'])==str(p['color']) and d['original_transform']=={'position':p['position'],'matrix':p['matrix']},'Original transform mismatch')
            require((d['modified_transform'] is None)==(kind=='missing'),'Modified transform mismatch')
            require(d['validation_status'] in ('candidate_passed','candidate_uncertain') and d['verified'] is False,'Unexpected verification status')
            require(d['training_eligible'] == (d['validation_status']=='candidate_passed'),'Eligibility mismatch')
            require(d['training_eligible'] or (kind=='missing' and d['uncertainty']),'Unexpected review-only candidate')
            counts[kind]+=1
        require(all(counts[k]==summary['generated'].get(k,0) and counts[k]<=budget[k] for k in TYPES),'Error counts mismatch')
        return [folder/'summary.json',self.paths('collision',s),*labels,*models]

    def error_stage(self):
        for s in self.selected:
            folder=self.errors/f'step_{s:03d}'
            def action(s=s,folder=folder):
                if folder.exists():
                    recovery=self.work/'recovery'/f'step_{s:03d}_{time.time_ns()}'
                    recovery.parent.mkdir(parents=True,exist_ok=True); folder.rename(recovery)
                self.blender(f'errors_{s:03d}','generate_errors_v4.py','--step',s,'--max-move',self.a.max_move,'--ldraw',self.a.ldraw)
                self.validate_errors(s)
            self.task(f'errors_{s:03d}',action,lambda s=s:self.validate_errors(s))
        counts=Counter(); rows=[]
        for s in self.selected:
            report=read(self.errors/f'step_{s:03d}'/'summary.json'); rows.append(report); counts.update(report['generated'])
        eligible=Counter(); review=Counter()
        for s in self.selected:
            for path in (self.errors/f'step_{s:03d}').glob('*/label.json'):
                label=read(path); (eligible if label['training_eligible'] else review)[label['error_type']]+=1
        result={'status':'PASS','physical_validity':'candidate_only','counts':dict(counts),'eligible_counts':dict(eligible),'review_only_counts':dict(review),'steps':rows}
        write(self.work/'errors_report.json',result)
        print(f'[ERROR GENERATION PASS] {self.uid}: {dict(counts)}',flush=True)

    def convert_stage(self):
        jobs=[]
        for s in self.selected:
            jobs.append((s,'normal',self.normal/f'step_{s:03d}.mpd',None,self.blends/'normal'/self.assembly/f'step_{s:03d}.blend'))
        for s,name,mpd,label,out in jobs:
            task=f'convert_{s:03d}_{name}'
            def action(s=s,task=task,mpd=mpd,label=label,out=out):
                out.parent.mkdir(parents=True,exist_ok=True)
                # Keep failed raw BLEND and its diagnostics under recovery, never overwrite a completed output.
                td=Path(tempfile.mkdtemp(prefix='convert_',dir=out.parent))
                try:
                    raw=Path(td)/'raw.blend'; matched=Path(td)/'matched.blend'
                    self.blender(task+'_raw','convert_models.py','--input',mpd,'--output',raw,'--ldraw',self.a.ldraw)
                    cmd=['--parts',self.paths('parts',s),'--output',matched,'--product-id',self.product,'--assembly-id',self.assembly,'--source-mpd',mpd,'--ldraw',self.a.ldraw]
                    if label: cmd+=['--label',label]
                    self.blender(task+'_match','match_instances.py',*cmd,base=raw)
                    require(matched.is_file() and matched.stat().st_size>0,'Matched BLEND missing')
                    # Reopen actual final file in Blender; validate scene metadata and part IDs.
                    expected={p['instance_id'] for p in read(self.paths('parts',s))}
                    if label and read(label)['error_type']=='missing': expected.remove(read(label)['instance_id'])
                    expr=("import bpy; s=bpy.context.scene; from collections import defaultdict; "
                          f"assert s['product_id']=={self.product!r} and s['submodel']=={self.assembly!r} and s['target_step']=={s}; "
                          "groups=defaultdict(list); "
                          "[groups[o['instance_id']].append(o) for o in s.objects if o.type=='MESH' and len(o.data.vertices)>0]; "
                          f"assert set(groups)=={expected!r}; "
                          "assert all(sorted(o.get('component_index',0) for o in g)==list(range(len(g))) and all(o.get('component_count',1)==len(g) for o in g) for g in groups.values())")
                    self.run_cmd(task+'_verify',[self.a.blender,'-b',matched,'--python-exit-code','1','--python-expr',expr])
                    matched.replace(out)
                except BaseException:
                    recovery=self.work/'recovery'/f'{task}_{time.time_ns()}'
                    recovery.parent.mkdir(parents=True,exist_ok=True)
                    td.rename(recovery)
                    print(f'[CONVERT RECOVERY] {recovery}',flush=True)
                    raise
                else:
                    shutil.rmtree(td)
            self.task(task,action,lambda out=out:[out])
    def run(self):
        locks=self.a.runs_dir/'.locks'/self.profile/self.product; locks.mkdir(parents=True,exist_ok=True)
        with (locks/(self.assembly+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.prepare(); self.split_parts()
            if self.a.stop_after=='parts': return
            self.preflight()
            if self.a.stop_after=='preflight': return
            # Preserve a stable full-assembly signature while processing each stage independently.
            selected=self.selected[:]; results=[]
            try:
                for n in selected:
                    self.selected=[n]
                    try:
                        self.analysis_stage('snaps')
                        if self.a.stop_after not in ('snaps',): self.analysis_stage('connectivity')
                        if self.a.stop_after in ('errors','convert'): self.error_stage()
                        if self.a.stop_after=='convert': self.convert_stage()
                        results.append({'step':n,'status':'PASS'})
                    except (OSError,ValueError,RuntimeError,KeyError,subprocess.SubprocessError) as e:
                        print(f'[STAGE FAIL] {self.uid}/step_{n:03d}: {e}',file=sys.stderr,flush=True)
                        results.append({'step':n,'status':'FAIL','reason':str(e)})
                    write(self.work/'stage_progress.json',{'plan_sha256':self.signature['plan_sha256'],'stop_after':self.a.stop_after,'steps':results})
            finally: self.selected=selected
            write(self.work/'conversion_report.json',{'status':'PASS' if all(r['status']=='PASS' for r in results) and self.a.stop_after=='convert' else 'INCOMPLETE','normal_only':True,'steps':results,'stop_after':self.a.stop_after})
            require(all(r['status']=='PASS' for r in results),'Some stages failed; see stage_progress.json; completed tasks preserved')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=ROOT/'results/v32_full/full_v32_312_plan.json')
    p.add_argument('--input-dir',type=Path,default=ROOT/'assets/omr')
    p.add_argument('--runs-dir',type=Path,default=ROOT/'runs/v3_geometry')
    p.add_argument('--ldraw',type=Path,default=ROOT/'assets/ldraw')
    p.add_argument('--shadow',type=Path,default=ROOT/'assets/shadow')
    p.add_argument('--blender',type=Path,default=Path(MAC_BLENDER))
    p.add_argument('--assembly',action='append',help='Product/assembly UID; repeat to select several')
    p.add_argument('--stop-after',choices=STAGES,default='parts')
    p.add_argument('--max-move',type=float,default=60)
    p.add_argument('--strict-library-hash',action='store_true',help='Read all referenced library file contents once per invocation; bypass disk digest cache')
    p.add_argument('--library-read-timeout',type=float,default=180,help='Per-file read timeout in seconds; 0 disables')
    a=p.parse_args()
    for name in ('plan','input_dir','runs_dir','ldraw','shadow','blender'): setattr(a,name,getattr(a,name).expanduser().resolve())
    require(math.isfinite(a.max_move) and a.max_move>0,'Invalid max-move')
    plan=read(a.plan); recorded=plan.pop('plan_sha256')
    require(digest(plan)==recorded and plan['schema_version']==1 and plan['status']=='PLAN_ONLY','Plan hash/schema mismatch')
    plan['plan_sha256']=recorded
    require(plan['profile']['profile_id']=='full_v32_312','Full runner requires its own profile')
    groups=defaultdict(list)
    for j in plan['stages']: groups[f'{j["product_id"]}/{j["assembly_id"]}'].append(j)
    require(groups and (not a.assembly or set(a.assembly)<=set(groups)),'Requested assembly missing in plan')
    if a.stop_after in ('errors','convert'):
        require(a.blender.is_file(),f'Blender missing: {a.blender}')
        version=subprocess.check_output([str(a.blender),'--version'],text=True).splitlines()[0]
        require(re.match(r'^Blender 4\.2\.1(?:\s|$)',version) is not None,f'Blender 4.2.1 required: {version}')
    require(math.isfinite(a.library_read_timeout) and a.library_read_timeout>=0,'Invalid library read timeout')
    a.library_session=None
    if a.stop_after!='parts':
        from v3.geometry_preflight import LibrarySession
        a.library_session=LibrarySession(a.ldraw,a.shadow,cache_dir=a.runs_dir/'.library_cache',
            strict=a.strict_library_hash,read_timeout=a.library_read_timeout)
    results=[]
    for uid,jobs in groups.items():
        if a.assembly and uid not in a.assembly: continue
        try:
            runner=Assembly(a,plan,jobs); runner.run()
            results.append({'assembly':uid,'status':'PASS','workspace':str(runner.work)})
        except (OSError,ValueError,RuntimeError,KeyError,subprocess.SubprocessError) as e:
            print(f'[FAIL] {uid}: {e}',file=sys.stderr,flush=True); results.append({'assembly':uid,'status':'FAIL','reason':str(e)})
    report={'status':'PASS' if all(r['status']=='PASS' for r in results) else 'FAIL','stop_after':a.stop_after,'plan_sha256':recorded,'assemblies':results,'rendering_executed':False}
    out=a.runs_dir/ident(plan['profile']['profile_id'])/f'geometry_report_{a.stop_after}_{time.time_ns()}.json'; write(out,report)
    print(json.dumps(report,ensure_ascii=False,indent=2)); print('Report:',out)
    return 0 if report['status']=='PASS' else 1

if __name__=='__main__':
    try: sys.exit(main())
    except KeyboardInterrupt: print('\n[STOP] Run the same command to resume.',file=sys.stderr); sys.exit(130)
    except (OSError,ValueError,RuntimeError,KeyError,subprocess.SubprocessError) as e: print('[FAIL]',e,file=sys.stderr); sys.exit(1)
