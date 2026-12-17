#!/usr/bin/env python3
"""V3.2 full: render 5-degree restricted canonical images, preserving geometry."""
from __future__ import annotations
import argparse, csv, fcntl, os, re, shutil, signal, subprocess, sys, tempfile, time
import contextlib
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from PIL import Image
from v3.render_common import read, write, sha, digest, require, validate_arrays, bbox, TYPES
from v3.render_v32_common import pose_angles, quality_v31, VERSION, CAPS, expand_views, verify_frames_v32, match_key, matched_pairs

ROOT=Path(__file__).resolve().parents[2]
WORKER=Path(__file__).with_name('v3')/'render_rgbd_v32_worker.py'
UPGRADE=Path(__file__).with_name('v3')/'render_v32_common.py'
COMMON=Path(__file__).with_name('v3')/'render_common.py'

def ident(s):
    require(isinstance(s,str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',s),'Invalid identifier: '+str(s));return s

def verify_geometry(work,plan,stage):
    state=read(work/'geometry_state.json');sig=state['signature'];require(sig['plan_sha256']==plan['plan_sha256'] and sig['source_sha256']==stage['source_sha256'],'Geometry plan mismatch')
    require(sha(work/'input.mpd')==sig['source_sha256'],'Geometry source changed')
    require(any(r['step']==stage['step'] and r['status']=='PASS' for r in read(work/'conversion_report.json')['steps']),'Stage conversion did not pass')
    s=stage['step'];assembly=stage['assembly_id'];step=f'step_{s:03d}'
    def check(task):
        files=state['done'].get(task);require(bool(files),'Missing geometry task '+task)
        for name,h in files.items():
            path=(work/name).resolve();require(path.is_relative_to(work) and path.is_file() and sha(path)==h,'Geometry output changed: '+str(path))
        return files
    check(f'parts_{s:03d}');error_files=check(f'errors_{s:03d}');check(f'convert_{s:03d}_normal')
    parts=work/'assets/parsed_parts'/f'{assembly}_{step}.json';normal=work/'models/blend_42/normal'/assembly/(step+'.blend')
    canonical=stage['canonical'];require(sha(parts)==canonical['current_parts']['sha256'] and sha(normal)==canonical['normal_blend']['sha256'],'Approved geometry changed');require(str(parts.relative_to(work))==canonical['current_parts']['path'] and str(normal.relative_to(work))==canonical['normal_blend']['path'],'Approved geometry path changed')
    labels=[];counts=Counter();review=Counter()
    for path in sorted((work/'models/errors_v4'/assembly/step).glob('*/label.json')):
        require(str(path.relative_to(work)) in error_files,'Untracked error label: '+str(path))
        d=read(path);kind=d['error_type'];case=ident(path.parent.name)
        require(kind in TYPES and d['target_step']==s and d['product_id']==stage['product_id'] and d['submodel']==assembly,'Label metadata mismatch')
        require(d['training_eligible']==(d['validation_status']=='candidate_passed') and d['verified'] is False,'Invalid eligibility')
        if d['training_eligible']:
            labels.append((case,path,normal));counts[kind]+=1
        else:review[kind]+=1
    return parts,normal,labels,dict(counts),dict(review)

def expected_paths(views,normal):
    paths=['frames.json'] if normal else []
    for v in views:
        name=v['view_id'].rsplit('/',1)[-1]
        for role in (['reference','normal_query'] if normal else ['error_query']):
            paths += [f'{role}/{name}/{f}' for f in ['rgb.png','rgb_clean.png','instance_mask.png','object_mask.png','depth.npy','annotation.json']+([] if normal else ['target_mask.png'])]
    return paths

def verify_sample(path,stage,role,view,parts,label,frame,profile):
    ann=read(path/'annotation.json');n=profile['resolution'];require(ann['stage_id']==stage['stage_id'] and ann['view_id']==view and ann['variant']==role and ann['resolution']==[n,n],'Sample metadata mismatch')
    require(ann['camera']==frame['reference_camera' if role=='reference' else 'camera'] and ann['environment']==frame['reference_environment' if role=='reference' else 'query_environment'],'Frame plan mismatch')
    require(ann['source_error_label']==label,'Source error label mismatch')
    ids={p['instance_id']:i+1 for i,p in enumerate(parts)};expected=set(ids)
    if label and label['error_type']=='missing':expected.remove(label['instance_id'])
    rows=ann['parts'];require({p['instance_id'] for p in rows}==expected and len(rows)==len(expected) and all(p['mask_id']==ids[p['instance_id']] for p in rows),'Logical mask IDs mismatch')
    with Image.open(path/'rgb.png') as im:rgb=np.array(im)
    with Image.open(path/'rgb_clean.png') as im:clean=np.array(im)
    require(clean.shape==rgb.shape and clean.dtype==np.uint8 and ann.get('dataset_version')==VERSION and 'photometric' in ann['environment'],'Photometric metadata mismatch')
    with Image.open(path/'instance_mask.png') as im:seg=np.array(im)
    with Image.open(path/'object_mask.png') as im:obj=np.array(im)
    depth=np.load(path/'depth.npy',allow_pickle=False)
    fg=validate_arrays(rgb,seg,depth,[ids[i] for i in expected],n)
    require(depth.dtype==np.float32 and np.isnan(depth[~fg]).all(),'Depth contract mismatch')
    require(np.array_equal(obj,fg.astype(np.uint8)*255),'Object mask mismatch')
    require(ann['object_bbox_xywh']==bbox(fg),'Object bbox mismatch')
    require(ann['depth']['raycast_check']['status']=='PASS','Raycast check missing')
    counts=np.bincount(seg.ravel().astype(int),minlength=len(ids)+1)
    require(all(p['visible_pixels']==int(counts[p['mask_id']]) and p['visible']==bool(counts[p['mask_id']]) for p in rows),'Part visibility mismatch')
    if label:
        with Image.open(path/'target_mask.png') as im:target=np.array(im)
        expected_mask=seg==ids[label['instance_id']]
        require(np.array_equal(target,expected_mask.astype(np.uint8)*255) and ann['target_visible_pixels']==int(expected_mask.sum()),'Target mask mismatch')
    return ann,seg,rgb

class BlenderWorkerFailure(RuntimeError):
    pass


def blenderproc_command(bp, script, *args):
    # On macOS BlenderProc 2.8.0's custom-path branch cannot find
    # the version directory inside Blender.app. Use its managed layout.
    if os.environ.get('LEGO_FULL_BACKEND') == 'METAL':
        location = ['--blender-install-path', os.environ['LEGO_FULL_INSTALL_ROOT']]
    else:
        location = ['--custom-blender-path', os.environ['LEGO_FULL_BLENDER_DIR']]
    return [bp, 'run', *location, '--temp-dir', os.environ.get('LEGO_FULL_TEMP','/tmp'), str(script), *map(str,args)]


def run_worker(bp,job,log):
    cmd=blenderproc_command(bp, WORKER, '--job', job)
    print('[BLENDERPROC COMMAND]',cmd,flush=True)
    print('[RUN]',job, '| log:',log,flush=True)
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a',encoding='utf-8') as f:
        proc=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',bufsize=1,start_new_session=True)
        try:
            for line in proc.stdout:
                f.write(line);f.flush();print(line,end='',flush=True)
            code=proc.wait()
        except KeyboardInterrupt:
            try:os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            raise
    if code != 0:
        raise BlenderWorkerFailure(f'BlenderProc exit {code}; log: {log}')

def render_batch(a,plan,stage,views,parts,blend,label_path,case,base,frames_path=None):
    normal=label_path is None;paths=expected_paths(views,normal);label=read(label_path) if label_path else None
    signature={'plan_sha256':plan['plan_sha256'],'stage_id':stage['stage_id'],'case':case,'views':views,'profile':plan['profile'],'parts_sha256':sha(parts),'blend_sha256':sha(blend),'label_sha256':sha(label_path) if label_path else None,'frames_sha256':sha(frames_path) if frames_path else None,'worker_sha256':sha(WORKER),'common_sha256':sha(COMMON),'upgrade_sha256':sha(UPGRADE),'runner_sha256':sha(__file__)}
    def verify(folder):
        frames=read(folder/'frames.json' if normal else frames_path)['frames'];require([f['view_id'] for f in frames]==[v['view_id'] for v in views],'Frame list mismatch')
        verify_frames_v32(frames,views,stage)
        rows=read(parts)
        for v,f in zip(views,frames):
            name=v['view_id'].rsplit('/',1)[-1];angle,rot=pose_angles(f['reference_camera'],f['camera']);require(angle<=5+1e-8 and rot<=5+1e-8 and abs(angle-f['pair_angle_deg'])<1e-6 and abs(rot-f['relative_rotation_deg'])<1e-6,'Angle contract mismatch');require(f['reference_camera']['camera_seed']==v['camera_seed'] and f['camera']['camera_seed']==v['camera_seed'] and f['reference_environment']['seed']==v['reference_environment_seed'] and f['query_environment']['seed']==v['query_environment_seed'],'Frame seed mismatch')
            for role in (['reference','normal_query'] if normal else ['error_query']):verify_sample(folder/role/name,stage,role,v['view_id'],rows,label,f,plan['profile'])
        return {p:sha(folder/p) for p in paths}
    if base.exists():
        done=read(base/'complete.json');require(done['signature']==signature,'Render signature changed; select a new --run-id: '+str(base));require(verify(base)==done['files'],'Render output changed: '+str(base));print('[SKIP]',base,flush=True);return
    base.parent.mkdir(parents=True,exist_ok=True);temp=Path(tempfile.mkdtemp(prefix='.render_',dir=base.parent));out=temp/'data'
    try:
        job={'stage':stage,'views':views,'profile':plan['profile'],'case':case,'parts':str(parts),'blend':str(blend),'label':str(label_path) if label_path else None,'frames':str(frames_path) if frames_path else None,'output':str(out)}
        write(temp/'job.json',job);run_worker(a.blenderproc,temp/'job.json',a.out/'logs'/stage['stage_id']/(case+'.log'))
        files=verify(out);write(out/'complete.json',{'signature':signature,'files':files});out.rename(base)
    except BaseException:
        rec=a.out/'recovery'/stage['stage_id']/(case+'_'+str(time.time_ns()));rec.parent.mkdir(parents=True,exist_ok=True);temp.rename(rec);print('[RECOVERY]',rec,flush=True);raise
    else:shutil.rmtree(temp)

def pair_rows(stage,views,normal,errors,profile,out):
    frames=read(normal/'frames.json')['frames'];rows=[]
    for v,f in zip(views,frames):
        name=v['view_id'].rsplit('/',1)[-1];ref=normal/'reference'/name;nq=normal/'normal_query'/name
        with Image.open(nq/'instance_mask.png') as im:ns=np.array(im)
        with Image.open(nq/'rgb_clean.png') as im:nrgb=np.array(im,dtype=np.float32)
        for case,label_path,base in errors:
            label=read(label_path);eq=base/'error_query'/name;ann=read(eq/'annotation.json');mid=ann['target_mask_id']
            with Image.open(eq/'instance_mask.png') as im:es=np.array(im)
            with Image.open(eq/'rgb_clean.png') as im:ergb=np.array(im,dtype=np.float32)
            expected=ns==mid;actual=es==mid;union=expected|actual;num=int(union.sum())
            # Initial observability heuristic, NOT verified physical or real-photo observability.
            mae=float(np.abs(nrgb-ergb)[union].mean()) if num else 0.
            quality=quality_v31(label['error_type'],int(expected.sum()),int(actual.sum()),mae,profile['resolution'])
            dest=out/'pairs'/stage['stage_id']/case/name;dest.mkdir(parents=True,exist_ok=True)
            for filename,mask in [('expected_mask.png',expected),('actual_mask.png',actual),('correction_mask.png',union)]:Image.fromarray(mask.astype(np.uint8)*255).save(dest/filename)
            row={'pair_id':v['view_id']+'/'+case,'stage_id':stage['stage_id'],'product_id':stage['product_id'],'assembly_id':stage['assembly_id'],'step':stage['step'],'view_id':v['view_id'],'error_type':label['error_type'],'target_instance_id':label['instance_id'],'reference_dir':str(ref.relative_to(out)),'normal_query_dir':str(nq.relative_to(out)),'error_query_dir':str(eq.relative_to(out)),'expected_mask_path':str((dest/'expected_mask.png').relative_to(out)),'actual_mask_path':str((dest/'actual_mask.png').relative_to(out)),'correction_mask_path':str((dest/'correction_mask.png').relative_to(out)),'expected_pixels':int(expected.sum()),'actual_pixels':int(actual.sum()),'local_mae':mae,'pair_angle_deg':f['pair_angle_deg'],'relative_rotation_deg':f['relative_rotation_deg'],'angle_bin':f['angle_bin'],**quality}
            rows.append(row)
    return rows

