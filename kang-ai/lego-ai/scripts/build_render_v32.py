#!/usr/bin/env python3
"""V3.2: render matched 0/5/10/30 degree canonical experiments, preserving geometry."""
from __future__ import annotations
import argparse, csv, fcntl, os, re, shutil, signal, subprocess, sys, tempfile, time
import contextlib
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from PIL import Image
from v3.render_common import read, write, sha, digest, require, validate_arrays, bbox, TYPES
from v3.render_v32_common import pose_angles, quality_v31, VERSION, CAPS, validate_canonical, expand_views, verify_frames_v32, match_key, matched_pairs

ROOT=Path(__file__).resolve().parents[1]
WORKER=ROOT/'scripts/v3/render_rgbd_v32_worker.py'
UPGRADE=ROOT/'scripts/v3/render_v32_common.py'
COMMON=ROOT/'scripts/v3/render_common.py'

def ident(s):
    require(isinstance(s,str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',s),'Invalid identifier: '+str(s));return s

def verify_geometry(work,plan,stage):
    state=read(work/'geometry_state.json');sig=state['signature'];require(sig['plan_sha256']==plan['plan_sha256'] and sig['source_sha256']==stage['source_sha256'],'Geometry plan mismatch')
    require(sha(work/'input.mpd')==sig['source_sha256'],'Geometry source changed')
    require(read(work/'conversion_report.json')['status']=='PASS','Conversion did not pass')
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
            check(f'convert_{s:03d}_{case}');blend=work/'models/blend_42/errors'/assembly/step/(case+'.blend');labels.append((case,path,blend));counts[kind]+=1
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

def run_worker(bp,job,log):
    cmd=[bp,'run',str(WORKER),'--job',str(job)]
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
    require(code==0,'BlenderProc failed; log: '+str(log))

def render_batch(a,plan,stage,views,parts,blend,label_path,case,base,frames_path=None):
    normal=label_path is None;paths=expected_paths(views,normal);label=read(label_path) if label_path else None
    signature={'plan_sha256':plan['plan_sha256'],'stage_id':stage['stage_id'],'case':case,'views':views,'profile':plan['profile'],'parts_sha256':sha(parts),'blend_sha256':sha(blend),'label_sha256':sha(label_path) if label_path else None,'frames_sha256':sha(frames_path) if frames_path else None,'worker_sha256':sha(WORKER),'common_sha256':sha(COMMON),'upgrade_sha256':sha(UPGRADE),'runner_sha256':sha(__file__)}
    def verify(folder):
        frames=read(folder/'frames.json' if normal else frames_path)['frames'];require([f['view_id'] for f in frames]==[v['view_id'] for v in views],'Frame list mismatch')
        verify_frames_v32(frames,views,stage)
        rows=read(parts)
        for v,f in zip(views,frames):
            name=v['view_id'].rsplit('/',1)[-1];angle,rot=pose_angles(f['reference_camera'],f['camera']);require(angle<=30+1e-8 and rot<=30+1e-8 and abs(angle-f['pair_angle_deg'])<1e-6 and abs(rot-f['relative_rotation_deg'])<1e-6,'Angle contract mismatch');require(f['reference_camera']['camera_seed']==v['camera_seed'] and f['camera']['camera_seed']==v['camera_seed'] and f['reference_environment']['seed']==v['reference_environment_seed'] and f['query_environment']['seed']==v['query_environment_seed'],'Frame seed mismatch')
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

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,default=ROOT/'results/v3_planning/pilot_v3_plan.json');p.add_argument('--runs-dir',type=Path,default=ROOT/'runs/v3_geometry');p.add_argument('--output-dir',type=Path,default=ROOT/'dataset/v3_render');p.add_argument('--run-id',default='pilot_v32');p.add_argument('--assembly',action='append');p.add_argument('--step',type=int);p.add_argument('--views',type=int,choices=[1,2,3,4],default=4,help='Matched quartets per stage, 1 for smoke');p.add_argument('--canonical',type=Path,default=ROOT/'results/v32_canonical/pilot_v32_canonical.json');p.add_argument('--blenderproc',default='blenderproc');p.add_argument('--dry-run',action='store_true');p.add_argument('--resolution',type=int,choices=[512,768,1024],help='Optional render-only resolution; geometry plan unchanged');a=p.parse_args()
    a.runs_dir=a.runs_dir.expanduser().resolve();a.out=a.output_dir.expanduser().resolve()/ident(a.run_id);plan=read(a.plan);h=plan.pop('plan_sha256');require(digest(plan)==h and plan['status']=='PLAN_ONLY','Invalid plan');plan['plan_sha256']=h;profile=ident(plan['profile']['profile_id']);plan['profile']=dict(plan['profile']);plan['profile']['resolution']=a.resolution or plan['profile']['resolution']
    c=read(a.canonical);approved=validate_canonical(c,plan);plan['profile']['canonical_sha256']=c['canonical_sha256'];plan['profile']['v31_helper_sha256']=sha(ROOT/'scripts/v3/render_v31_common.py');plan['profile']['angle_caps']=list(CAPS);plan['profile']['quartets_per_stage']=a.views
    stages=[dict(s,canonical=approved[s['stage_id']]) for s in plan['stages'] if s['stage_id'] in approved and (not a.assembly or s['stage_id'].rsplit('/',1)[0] in a.assembly) and (a.step is None or s['step']==a.step)];require(stages,'No selected stages')
    if not a.dry_run:
        a.blenderproc=shutil.which(a.blenderproc);require(a.blenderproc,'BlenderProc executable missing')
        a.out.mkdir(parents=True,exist_ok=True)
    # Prevent concurrent writers to the same render run (geometry is read-only under shared locks).
    with contextlib.ExitStack() as stack:
        if not a.dry_run:
            run_lock=stack.enter_context((a.out/'render.lock').open('a'));fcntl.flock(run_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            contract={'dataset_version':VERSION,'plan_sha256':h,'resolution':plan['profile']['resolution'],'canonical_sha256':c['canonical_sha256'],'quartets_per_stage':a.views,'code_sha256':{str(x.name):sha(x) for x in (WORKER,UPGRADE,COMMON,Path(__file__),ROOT/'scripts/v3/render_v31_common.py')}}
            marker=a.out/'run_contract.json'
            if marker.exists():require(read(marker)==contract,'Run contract changed; choose a new --run-id')
            else:
                require(not (a.out/'products').exists() and not (a.out/'manifests').exists(),'Existing non-V3.2 output; choose a new --run-id');write(marker,contract)
        return execute(a,plan,h,profile,stages)

def execute(a,plan,h,profile,stages):
    results=[];rows=[];normals=[];occupancies=[];counts=Counter();review=Counter();frames_total=0
    for s in stages:
        uid=s['stage_id'].rsplit('/',1)[0];prod=ident(s['product_id']);assembly=ident(s['assembly_id']);step=f'step_{s["step"]:03d}';require(s['stage_id']==f'{prod}/{assembly}/{step}','Invalid stage ID');work=(a.runs_dir/profile/prod/assembly).resolve();views=expand_views(s,a.views);require(views,'No views')
        try:
            lockpath=a.runs_dir/'.locks'/profile/prod/(assembly+'.lock');require(lockpath.is_file(),'Geometry lock missing')
            with lockpath.open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
                parts,normal,labels,c,r=verify_geometry(work,plan,s);counts.update(c);review.update(r);num=len(views)*(2+len(labels));frames_total+=num
                print(f'[PLAN] {s["stage_id"]} eligible={c} review={r} images={num}',flush=True)
                if not a.dry_run:
                    dest=a.out/'products'/s['stage_id'];normal_dest=dest/'normal';render_batch(a,plan,s,views,parts,normal,None,'normal',normal_dest)
                    done=[]
                    for case,label,blend in labels:
                        base=dest/'errors'/case;render_batch(a,plan,s,views,parts,blend,label,case,base,normal_dest/'frames.json');done.append((case,label,base))
                    new_rows=pair_rows(s,views,normal_dest,done,plan['profile'],a.out)
                    for row in new_rows:
                        row['condition_deg'],row['matched_id']=match_key(row);row['target_is_new']=row['target_instance_id'] in s['canonical']['target_instance_ids']
                    rows.extend(new_rows)
                    for f in read(normal_dest/'frames.json')['frames']:
                        name=f['view_id'].rsplit('/',1)[-1];ann=read(normal_dest/'normal_query'/name/'annotation.json');occupancies.append(sum(p['visible_pixels'] for p in ann['parts'])/plan['profile']['resolution']**2);normals.append({'sample_id':f['view_id']+'/normal_query','stage_id':s['stage_id'],'product_id':prod,'assembly_id':assembly,'step':s['step'],'view_id':f['view_id'],'label':'normal','reference_dir':str((normal_dest/'reference'/name).relative_to(a.out)),'query_dir':str((normal_dest/'normal_query'/name).relative_to(a.out)),'pair_angle_deg':f['pair_angle_deg'],'angle_bin':f['angle_bin']})
            results.append({'stage_id':s['stage_id'],'status':'PASS','eligible':c,'review_only':r,'images':num})
        except (RuntimeError,OSError,ValueError,KeyError,subprocess.SubprocessError) as e:
            print('[FAIL]',s['stage_id'],e,file=sys.stderr,flush=True);results.append({'stage_id':s['stage_id'],'status':'FAIL','reason':str(e)})
    report={'status':'PASS' if all(r['status']=='PASS' for r in results) else 'FAIL','dry_run':a.dry_run,'plan_sha256':h,'eligible_counts':{k:counts[k] for k in TYPES},'review_only_counts':{k:review[k] for k in TYPES},'planned_images':frames_total,'pair_count':len(rows),'selected_stages':len(stages),'full_approved_scope':len(stages)==8 and a.views==4,'dataset_version':VERSION,'canonical_sha256':plan['profile']['canonical_sha256'],'quartets_per_stage':a.views,'angle_caps':list(CAPS),'resolution':plan['profile']['resolution'],'quality_counts':dict(Counter(r['quality_status'] for r in rows)),'quality_by_type':{k:dict(Counter(r['quality_status'] for r in rows if r['error_type']==k)) for k in TYPES},'angle_counts':dict(Counter(r['angle_bin'] for r in rows)),'states_without_full_view':sorted({(r['stage_id'],r['pair_id'].rsplit('/',1)[-1]) for r in rows}-{(r['stage_id'],r['pair_id'].rsplit('/',1)[-1]) for r in rows if r['four_class_eligible']}),'stages':results}
    if not a.dry_run:
        report['max_pair_angle_deg']=max((r['pair_angle_deg'] for r in rows),default=None);report['max_relative_rotation_deg']=max((r['relative_rotation_deg'] for r in rows),default=None)
        report['normal_query_object_occupancy']={'min':min(occupancies),'median':float(np.median(occupancies)),'max':max(occupancies)} if occupancies else None
        report['states_without_evidence_view']=sorted({(r['stage_id'],r['pair_id'].rsplit('/',1)[-1]) for r in rows}-{(r['stage_id'],r['pair_id'].rsplit('/',1)[-1]) for r in rows if r['binary_error_candidate']})
        # Keep manifests tied to this selection; do not silently overwrite a full manifest with a smoke subset.
        key=digest({'stages':[s['stage_id'] for s in stages],'views':a.views,'resolution':plan['profile']['resolution'],'version':VERSION})[:12];write(a.out/'reports'/f'render_{key}.json',report);write(a.out/'manifests'/f'pairs_{key}.json',rows)
        samples=normals+[{**{k:r[k] for k in ('stage_id','product_id','assembly_id','step','view_id','reference_dir','pair_angle_deg','angle_bin','target_is_new')},'sample_id':r['pair_id'],'label':r['error_type'],'query_dir':r['error_query_dir'],'expected_mask_path':r['expected_mask_path'],'actual_mask_path':r['actual_mask_path'],'correction_mask_path':r['correction_mask_path']} for r in rows if r['four_class_eligible']]
        if report['status']=='PASS':
            full,groups=matched_pairs(rows)
            for sample in samples:sample['condition_deg'],sample['matched_id']=match_key(sample)
            matched=[s for s in samples if s['label']=='normal' or s['matched_id'] in full]
            report['matched_error_groups']=len(groups);report['matched_full_error_groups']=len(full);report['matched_new_target_error_groups']=sum(all(r['target_is_new'] for r in groups[k].values()) for k in full);report['matched_class_samples_by_condition']={str(cap):dict(Counter(s['label'] for s in matched if s['condition_deg']==cap)) for cap in CAPS};report['quality_by_condition']={str(cap):dict(Counter(r['quality_status'] for r in rows if r['condition_deg']==cap)) for cap in CAPS}
            write(a.out/'manifests'/f'matched_samples_{key}.json',matched)
        else:
            (a.out/'manifests'/f'matched_samples_{key}.json').unlink(missing_ok=True)
        report['four_class_samples']={k:sum(r['label']==k for r in samples) for k in ('normal',*TYPES)};report['manifest_complete']=report['status']=='PASS';write(a.out/'reports'/f'render_{key}.json',report)
        if report['manifest_complete']:
            write(a.out/'manifests'/f'judgement_samples_{key}.json',samples);write(a.out/'manifests'/f'partial_evidence_{key}.json',[r for r in rows if r['quality_status']=='partial_evidence']);write(a.out/'manifests'/f'abstain_candidates_{key}.json',[r for r in rows if r['abstain_candidate']])
        else:
            # Never expose a previous training manifest for a failed selection.
            for prefix in ('judgement_samples','partial_evidence','abstain_candidates'):
                (a.out/'manifests'/f'{prefix}_{key}.json').unlink(missing_ok=True)
        if rows:
            path=a.out/'manifests'/f'pairs_{key}.csv';tmp=path.with_suffix('.tmp');with_rows=sorted(rows,key=lambda r:r['pair_id'])
            with tmp.open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(with_rows[0]));w.writeheader();w.writerows(with_rows)
            tmp.replace(path)
    print(__import__('json').dumps(report,indent=2,ensure_ascii=False));return 0 if report['status']=='PASS' else 1

if __name__=='__main__':
    try:sys.exit(main())
    except KeyboardInterrupt:print('[STOP] Re-run the same command to resume.',file=sys.stderr);sys.exit(130)
    except (RuntimeError,OSError,ValueError,KeyError) as e:print('[FAIL]',e,file=sys.stderr);sys.exit(1)
