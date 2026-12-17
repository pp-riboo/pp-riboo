#!/usr/bin/env python3
"""V3.2 step 1: extract inspection targets from verified cumulative V3 parts.
Read-only geometry. No Blender, renderer, model training, or camera selection.
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import math
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n')
            f.flush()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def ident(s):
    need(isinstance(s, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', s), f'Invalid identifier: {s}')
    return s


def index_parts(rows):
    need(isinstance(rows, list), 'Parts must be a list')
    out = {}
    for p in rows:
        i = p['instance_id']
        need(isinstance(i, str) and re.fullmatch(r'root(?:/\d+)+', i) and i not in out, f'Duplicate/invalid instance: {i}')
        need(isinstance(p['part_id'], str) and p['part_id'].endswith('.dat'), f'Invalid part: {i}')
        need(isinstance(p['color'], str), f'Invalid color: {i}')
        xyz, m = p['position'], p['matrix']
        need(len(xyz)==3 and len(m)==3 and all(len(r)==3 for r in m), f'Invalid transform: {i}')
        need(all(math.isfinite(v) for v in xyz+[v for r in m for v in r]), f'Nonfinite transform: {i}')
        out[i] = p
    return out


def extract_new(previous, current):
    prev, cur = index_parts(previous), index_parts(current)
    need(bool(cur), 'Current stage is empty')
    changed = [i for i,p in prev.items() if cur.get(i)!=p]
    need(not changed, f'Noncumulative stage or unstable IDs: {changed[:8]}')
    new = [p for i,p in cur.items() if i not in prev]
    need(bool(new), 'No new parts in nonempty MPD step')
    return new


def verified_file(work, state, task, path):
    need(path.resolve().is_relative_to(work), f'Unsafe path: {path}')
    rel = path.relative_to(work).as_posix()
    want = state['done'].get(task, {}).get(rel)
    need(isinstance(want, str) and path.is_file() and sha(path)==want, f'Unverified geometry output: {task} {rel}')
    return {'path': rel, 'sha256': want}


def stage_record(work, state, plan, s):
    n = s['step']; assembly = s['assembly_id']
    need(type(n) is int and n>=1, 'Invalid step number')
    base = work/'assets/parsed_parts'
    def parts_at(k):
        path = base/f'{assembly}_step_{k:03d}.json'
        info = verified_file(work, state, f'parts_{k:03d}', path)
        return read(path), info
    cur, cur_info = parts_at(n)
    prev, prev_info = parts_at(n-1) if n>1 else ([], None)
    need(len(cur)==s['expected_part_references'], 'Plan part count mismatch')
    new = extract_new(prev, cur)
    xyz = [p['position'] for p in new]
    # Insertion origins, NOT mesh centroid/bounding box or visible surface.
    origins = {'min':[min(p[k] for p in xyz) for k in range(3)],
               'max':[max(p[k] for p in xyz) for k in range(3)],
               'mean':[sum(p[k] for p in xyz)/len(xyz) for k in range(3)]}
    normal = work/'models/blend_42/normal'/assembly/f'step_{n:03d}.blend'
    normal_info = None
    if f'convert_{n:03d}_normal' in state['done']:
        normal_info = verified_file(work, state, f'convert_{n:03d}_normal', normal)
    return {'stage_id':s['stage_id'],'product_id':s['product_id'],'assembly_id':assembly,
            'step':n,'previous_step':n-1 if n>1 else None,
            'source_sha256':s['source_sha256'],'previous_count':len(prev),'current_count':len(cur),
            'new_count':len(new),'new_instance_ids':[p['instance_id'] for p in new],
            'new_parts':new,'new_insertion_origins_ldu':origins,
            'current_parts':cur_info,'previous_parts':prev_info,'normal_blend':normal_info,
            'ready_for_view_selection':normal_info is not None}


def build(plan, runs):
    need(plan.get('status')=='PLAN_ONLY', 'Expected V3 PLAN_ONLY plan')
    h = plan['plan_sha256']; need(digest({k:v for k,v in plan.items() if k!='plan_sha256'})==h, 'Plan hash mismatch')
    profile = ident(plan['profile']['profile_id']); records=[]; ids=set()
    need(bool(plan['stages']), 'Empty plan')
    for s in plan['stages']:
        p,a = ident(s['product_id']),ident(s['assembly_id'])
        n=s['step']; need(type(n) is int and n>=1, 'Invalid step')
        sid=f'{p}/{a}/step_{n:03d}'
        need(s['stage_id']==sid and sid not in ids, f'Duplicate/invalid stage ID: {sid}');ids.add(sid)
        work=(runs/profile/p/a).resolve();need(work.is_relative_to(runs),'Unsafe workspace')
        lockpath=runs/'.locks'/profile/p/(a+'.lock')
        need(lockpath.is_file(), f'Geometry lock missing: {lockpath}')
        # Shared read lock: do not race geometry generation/migration.
        with lockpath.open('r') as lock:
            fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
            state=read(work/'geometry_state.json');sig=state['signature']
            need(sig['plan_sha256']==h and sig['source_sha256']==s['source_sha256'], f'Geometry signature mismatch: {sid}')
            need(sha(work/'input.mpd')==s['source_sha256'], f'Source changed: {sid}')
            r=stage_record(work,state,plan,s)
            r['workspace_relative_to_runs']=work.relative_to(runs).as_posix()
            records.append(r)
            print(f'[TARGET PASS] {sid}: previous={r["previous_count"]} current={r["current_count"]} new={r["new_count"]} normal_blend={r["ready_for_view_selection"]}',flush=True)
    out={'status':'PASS','schema_version':1,'scope':'V3.2 canonical view target preparation; no camera angles selected',
         'plan_sha256':h,'profile_id':profile,'stage_numbering':'nonempty top-level MPD steps, not verified official manual steps',
         'target_policy':'all new logical instances versus immediately preceding MPD step; normal data only',
         'selected_stages':len(records),'total_new_instances':sum(r['new_count'] for r in records),
         'ready_for_view_selection':sum(r['ready_for_view_selection'] for r in records), 'stages':records}
    out['targets_sha256']=digest(out)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=ROOT/'results/v3_planning/pilot_v3_plan.json')
    p.add_argument('--runs-dir',type=Path,default=ROOT/'runs/v3_geometry')
    p.add_argument('--output',type=Path)
    a=p.parse_args();plan=read(a.plan)
    output=a.output or ROOT/'results/v32_canonical'/f'{ident(plan["profile"]["profile_id"])}_targets.json'
    data=build(plan,a.runs_dir.expanduser().resolve())
    # Explicitly separate report from geometry; never overwrite an existing different manifest.
    if output.exists():
        need(read(output)==data,f'Output contract changed: {output}; choose a new --output')
    else:
        atomic_write(output,data)
    print(json.dumps({k:v for k,v in data.items() if k!='stages'},ensure_ascii=False,indent=2))
    print('Saved:',output)
    return 0


if __name__=='__main__':
    try:
        sys.exit(main())
    except (ValueError,OSError,KeyError,TypeError) as e:
        print('[FAIL]',e,file=sys.stderr);sys.exit(1)
