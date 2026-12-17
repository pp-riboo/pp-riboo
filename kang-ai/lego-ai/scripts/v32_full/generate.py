#!/usr/bin/env python3
"""Full 312-stage geometry + normal-only canonical selection + 5 degree RGB-D generation.
No existing pilot output or environment is modified. All eligible stages are attempted.
"""
from __future__ import annotations
import argparse, collections, fcntl, json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from v3.render_common import read, write, sha, digest, require, TYPES
from v3.render_v32_common import VERSION, expand_views
import build_render_v32 as render
from build_v32_targets import stage_record
from build_v32_views import check_result, CONFIG, WORKER as VIEW_WORKER
from build_dataset_v3 import inspect_catalog
from v3.config import load_catalog, load_profile
from v3.plan_dataset import build_plan

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
PROFILE='full_v32_312'; RESULTS=ROOT/'results/v32_full'; RUNS=ROOT/'runs/v3_geometry'; PLAN=RESULTS/(PROFILE+'_plan.json')
AUTHORIZED_UUID='GPU-4ca69042-f302-5514-3c1d-9d5035f5e481'; PCI='02:00'
MAC_BLENDER=Path.home()/'blender/blender-4.2.1-macos-arm64/Blender.app/Contents/MacOS/Blender'
EXPECTED={'31048/lakeside_lodge':70,'31066/rover':20,'31066/shuttle':28,'31066/space_base':21,'31153/modern_house':75,'31157/peacock':42,'31161/phoenix':5,'31161/sea_serpent':25,'31161/dragon':26}


def make_plan():
    report=inspect_catalog(ROOT/'assets/omr',load_catalog(HERE/'products_v3.json'))
    require(report['status']=='PASS','MPD inspection failed: '+str(report['errors']))
    plan=build_plan(report['targets'],load_profile(HERE/'profile.json'))
    counts=collections.Counter(s['stage_id'].rsplit('/',1)[0] for s in plan['stages'])
    require(dict(counts)==EXPECTED,'Unexpected MPD stage counts: '+str(counts))
    require(plan['summary']['selected_stages']==312 and plan['summary']['max_unique_rgb_images']==9984,'Unexpected full plan')
    if PLAN.exists(): require(read(PLAN)==plan,'Plan changed; preserve existing data and use a new profile')
    else:write(PLAN,plan)
    print('[FULL PLAN]',json.dumps(plan['summary'],indent=2),flush=True)
    return plan


def code_fingerprints():
    return {str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob('*.py')) if '__pycache__' not in p.parts}


def server_env(a):
    # This workflow runs on Linux and intentionally never selects another GPU.
    require(sys.platform.startswith('linux'),'Run full generation on the authorized Linux server')
    row=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid,pci.bus_id','--format=csv,noheader'],text=True).strip().split(',')
    require(len(row)==2 and row[0].strip()==AUTHORIZED_UUID and re.search(r':'+PCI+r'\.\d$',row[1].strip().lower()),'Physical GPU 1 no longer matches the authorized device: '+str(row))
    os.environ['CUDA_VISIBLE_DEVICES']=AUTHORIZED_UUID;os.environ['LEGO_FULL_GPU_PCI']=PCI;os.environ['LEGO_FULL_BACKEND']='OPTIX'
    os.environ['LEGO_FULL_BLENDER_DIR']=str(a.blender.parent)
    os.environ['LEGO_FULL_TEMP']=str(a.temp_dir)
    # Separate Blender user config and add-on directory; leave AI training environment unchanged.
    scripts=ROOT/'assets/v32_full_blender_scripts'; config=ROOT/'assets/v32_full_blender_config'
    require((scripts/'addons/io_scene_importldraw').is_dir() or (scripts/'addons/io_scene_importldraw.py').is_file(),'ImportLDraw addon missing; use pack.py on Mac')
    config.mkdir(parents=True,exist_ok=True);a.temp_dir.mkdir(parents=True,exist_ok=True)
    addon_files={str(p.relative_to(scripts)):sha(p) for p in sorted(scripts.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}
    os.environ.update(BLENDER_USER_SCRIPTS=str(scripts),BLENDER_USER_CONFIG=str(config),LEGO_FULL_ADDON_SHA256=digest(addon_files),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONHASHSEED='0')
    require(a.blender.is_file() and a.blenderproc,'Blender or BlenderProc missing')
    ver=subprocess.check_output([str(a.blender),'--version'],text=True).splitlines()[0]
    require(re.match(r'^Blender 4\.2\.1(?:\s|$)',ver) is not None,'Expected Blender 4.2.1: '+ver)
    bp=subprocess.check_output([a.blenderproc,'--version'],text=True).strip();require(bp=='2.8.0','Expected BlenderProc 2.8.0: '+bp)
    expr="import bpy; bpy.ops.preferences.addon_enable(module='io_scene_importldraw'); assert hasattr(bpy.ops.import_scene, 'importldraw'); print('[IMPORTLDRAW PASS]')"
    subprocess.run([str(a.blender),'-b','--python-exit-code','1','--python-expr',expr],check=True)
    print('[SERVER PREFLIGHT PASS]',AUTHORIZED_UUID,PCI,flush=True)


def mac_env(a):
    require(sys.platform=='darwin','Metal is supported by this workflow only on macOS')
    require(a.blender.is_file() and a.blenderproc,'Blender or BlenderProc missing')
    app=a.blender.parents[2];require(app.suffix=='.app' and a.blender==app/'Contents/MacOS/Blender','Expected executable inside Blender.app')
    ver=subprocess.check_output([str(a.blender),'--version'],text=True).splitlines()[0]
    require(re.match(r'^Blender 4\.2\.1(?:\s|$)',ver) is not None,'Expected Blender 4.2.1: '+ver)
    bp=subprocess.check_output([a.blenderproc,'--version'],text=True).strip();require(bp=='2.8.0','Expected BlenderProc 2.8.0: '+bp)
    a.temp_dir.mkdir(parents=True,exist_ok=True)
    # Reuse the already installed local addon. Do not change Blender preferences on disk.
    expr="import bpy, importlib; bpy.ops.preferences.addon_enable(module='io_scene_importldraw'); assert hasattr(bpy.ops.import_scene, 'importldraw'); m=importlib.import_module('io_scene_importldraw'); print('LEGO_ADDON_FILE='+m.__file__); p=bpy.context.preferences.addons['cycles'].preferences; p.compute_device_type='METAL'; p.refresh_devices(); ds=[d for d in p.devices if d.type=='METAL']; assert len(ds)==1, [(d.type,d.id) for d in p.devices]; print('LEGO_METAL_ID='+ds[0].id)"
    cp=subprocess.run([str(a.blender),'-b','--python-exit-code','1','--python-expr',expr],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    print(cp.stdout,flush=True);require(cp.returncode==0,'Mac Blender/ImportLDraw/Metal preflight failed')
    paths=[l.split('=',1)[1].strip() for l in cp.stdout.splitlines() if l.startswith('LEGO_ADDON_FILE=')];devices=[l.split('=',1)[1].strip() for l in cp.stdout.splitlines() if l.startswith('LEGO_METAL_ID=')]
    require(len(paths)==len(devices)==1,'Cannot identify addon or Metal device')
    addon=Path(paths[0]).resolve();root=addon.parent if addon.name=='__init__.py' else addon.parent
    files=sorted(root.rglob('*')) if addon.name=='__init__.py' else [addon]
    hashes={str(p.relative_to(root)):sha(p) for p in files if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}
    require(bool(hashes),'ImportLDraw addon files missing')
    os.environ.update(LEGO_FULL_BLENDER_DIR=str(app),LEGO_FULL_TEMP=str(a.temp_dir),LEGO_FULL_BACKEND='METAL',LEGO_FULL_METAL_ID=devices[0],LEGO_FULL_ADDON_SHA256=digest(hashes),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONHASHSEED='0')
    install_root=app.parent.parent
    require(app == install_root/'blender-4.2.1-macos-arm64'/'Blender.app',
            'Expected existing BlenderProc managed macOS arm64 layout: '+str(app))
    os.environ['LEGO_FULL_INSTALL_ROOT']=str(install_root)
    # Run the actual BlenderProc CLI before any geometry or stage loop.
    with tempfile.TemporaryDirectory(prefix='bp_preflight_',dir=a.temp_dir) as tmp:
        probe=Path(tmp)/'probe.py'
        probe.write_text('import blenderproc as bproc\nimport bpy, os\nfrom pathlib import Path\nimport numpy as np\nfrom PIL import Image\nassert bpy.app.version[:3] == (4,2,1)\nassert Path(bpy.app.binary_path).resolve() == Path(os.environ["LEGO_FULL_EXPECTED_BINARY"]).resolve()\nbproc.init()\np = bpy.context.preferences.addons["cycles"].preferences\np.compute_device_type = "METAL"\np.refresh_devices()\nassert len([d for d in p.devices if d.type == "METAL" and d.id == os.environ["LEGO_FULL_METAL_ID"]]) == 1\nprint("[BLENDERPROC CLI PASS]", flush=True)\n')
        os.environ['LEGO_FULL_EXPECTED_BINARY']=str(a.blender)
        cmd=render.blenderproc_command(a.blenderproc,probe)
        print('[PREFLIGHT COMMAND]',cmd,flush=True)
        cp=subprocess.run(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        print(cp.stdout,flush=True)
        require(cp.returncode==0 and '[BLENDERPROC CLI PASS]' in cp.stdout,'BlenderProc CLI preflight failed; no stages started')
    print('[MAC PREFLIGHT PASS]',devices[0],flush=True)


def get_canonical(a,plan,s,work,state):
    t=stage_record(work,state,plan,s);require(t['ready_for_view_selection'],'Normal model missing')
    folder=RESULTS/'canonical'/s['stage_id'];contract={'plan_sha256':plan['plan_sha256'],'stage_id':s['stage_id'],'parts':t['current_parts'],'previous_parts':t['previous_parts'],'normal':t['normal_blend'],'config':CONFIG,'worker_sha':sha(VIEW_WORKER),'common_sha':sha(HERE/'v3/canonical_v32.py')}
    if folder.exists():
        done=read(folder/'complete.json');require(done['contract']==contract,'Canonical input changed: '+str(folder))
        for name,h in done['files'].items():
            p=folder/name;require(p.is_file() and p.resolve().is_relative_to(folder.resolve()) and sha(p)==h,'Canonical output changed')
        r=read(folder/'view_result.json');check_result(r,t)
    else:
        folder.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.canonical_',dir=folder.parent));log=RESULTS/'logs'/(s['stage_id']+'_views.log');log.parent.mkdir(parents=True,exist_ok=True)
        try:
            job=tmp/'job.json';write(job,{'out':str(tmp),'parts':str(work/t['current_parts']['path']),'stage':t,'config':CONFIG})
            with log.open('a') as f:
                subprocess.run([str(a.blender),'-b',str(work/t['normal_blend']['path']),'--python-exit-code','1','--python',str(VIEW_WORKER),'--','--job',str(job)],stdout=f,stderr=subprocess.STDOUT,check=True)
            r=read(tmp/'view_result.json');check_result(r,t);job.unlink()
            write(tmp/'complete.json',{'contract':contract,'files':{p.name:sha(p) for p in tmp.iterdir() if p.is_file()}});tmp.rename(folder)
        except BaseException:
            rec=RESULTS/'recovery'/s['stage_id']/('canonical_'+str(time.time_ns()));rec.parent.mkdir(parents=True,exist_ok=True);tmp.rename(rec);raise
    # One primary camera for every stage, even when some parts are not visible.
    # Additional candidate views are retained, not represented as human-approved.
    v=r['selected_views'][0];covered=set(v['covered']);ids=t['new_instance_ids']
    c={'stage_id':s['stage_id'],'source_sha256':s['source_sha256'],'camera':v['camera'],'candidate_id':v['candidate_id'],'target_instance_ids':ids,'covered_instance_ids':v['covered'],'uncovered_instance_ids':[i for i in ids if i not in covered],'estimated_visible_pixels_512':v['estimated_visible_pixels_512'],'current_parts':t['current_parts'],'normal_blend':t['normal_blend'],'selection_status':'FULL_COVERAGE' if covered==set(ids) else 'PARTIAL_COVERAGE','human_approved':False,'view_result_sha256':sha(folder/'view_result.json')}
    print('[CANONICAL]',s['stage_id'],c['selection_status'],f'{len(covered)}/{len(ids)}',flush=True)
    return c


def process_stage(a,plan,s,out):
    prod,assembly=s['product_id'],s['assembly_id'];work=(RUNS/PROFILE/prod/assembly).resolve();lock=RUNS/'.locks'/PROFILE/prod/(assembly+'.lock');require(lock.is_file(),'Geometry lock missing')
    with lock.open('r') as l:
        fcntl.flock(l,fcntl.LOCK_SH|fcntl.LOCK_NB)
        state=read(work/'geometry_state.json');require(state['signature']['plan_sha256']==plan['plan_sha256'] and state['signature']['source_sha256']==s['source_sha256'] and sha(work/'input.mpd')==s['source_sha256'],'Geometry source/plan mismatch')
        c=get_canonical(a,plan,s,work,state);s=dict(s,canonical=c)
        parts,normal,labels,eligible,review=render.verify_geometry(work,plan,s)
        views=expand_views(s,4);profile=dict(plan['profile'],canonical_sha256=digest(c),angle_caps=[5],quartets_per_stage=4)
        local_plan=dict(plan,profile=profile);args=SimpleNamespace(blenderproc=a.blenderproc,out=out)
        dest=out/'products'/s['stage_id'];normal_dest=dest/'normal';render.render_batch(args,local_plan,s,views,parts,normal,None,'normal',normal_dest)
        errors=[];failed=[]
        for case,label,blend in labels:
            base=dest/'errors'/case
            try:
                render.render_batch(args,local_plan,s,views,parts,blend,label,case,base,normal_dest/'frames.json');errors.append((case,label,base))
            except render.BlenderWorkerFailure:
                raise
            except (RuntimeError,OSError,ValueError,KeyError,subprocess.SubprocessError) as exc:
                failed.append({'case':case,'reason':str(exc)});print('[CASE FAIL]',s['stage_id'],case,exc,flush=True)
        pairs=render.pair_rows(s,views,normal_dest,errors,profile,out)
        for r in pairs:
            r['target_is_new']=r['target_instance_id'] in c['target_instance_ids'];r['condition_deg']=5;r['state_id']=r['stage_id']+'/'+r['pair_id'].rsplit('/',1)[-1]
        normals=[]
        for f in read(normal_dest/'frames.json')['frames']:
            name=f['view_id'].rsplit('/',1)[-1]
            normals.append({'sample_id':f['view_id']+'/normal_query','stage_id':s['stage_id'],'state_id':s['stage_id']+'/normal','product_id':prod,'assembly_id':assembly,'step':s['step'],'view_id':f['view_id'],'label':'normal','reference_dir':str((normal_dest/'reference'/name).relative_to(out)),'query_dir':str((normal_dest/'normal_query'/name).relative_to(out)),'pair_angle_deg':f['pair_angle_deg'],'angle_bin':f['angle_bin'],'condition_deg':5})
        info={'stage_id':s['stage_id'],'status':'PASS' if not failed else 'INCOMPLETE','canonical':c,'eligible_errors':eligible,'review_only_errors':review,'rendered_errors':len(errors),'failed_errors':failed,'images':len(views)*(2+len(errors)),'quality_counts':dict(collections.Counter(r['quality_status'] for r in pairs))}
        return info,pairs,normals


def sample_from_pair(r):
    keys=('stage_id','state_id','product_id','assembly_id','step','view_id','reference_dir','pair_angle_deg','angle_bin','condition_deg','target_is_new','target_instance_id','expected_mask_path','actual_mask_path','correction_mask_path','quality_status')
    return {**{k:r[k] for k in keys},'sample_id':r['pair_id'],'label':r['error_type'],'query_dir':r['error_query_dir']}


def render_all(a,plan,geometry_code):
    out=ROOT/'dataset/v3_render'/a.run_id;out.mkdir(parents=True,exist_ok=True)
    contract={'plan_sha256':plan['plan_sha256'],'dataset_version':VERSION,'code':code_fingerprints(),'resolution':512,'angle_cap':5,'views':4,'gpu_uuid':AUTHORIZED_UUID if sys.platform.startswith('linux') else os.environ['LEGO_FULL_METAL_ID'],'renderer':os.environ['LEGO_FULL_BACKEND'],'addon_sha256':os.environ['LEGO_FULL_ADDON_SHA256'],'error_mesh_policy':'normal_instance_delta'}
    with (out/'render.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        marker=out/'run_contract.json'
        if marker.exists():require(read(marker)==contract,'Run contract changed; choose a new run ID')
        else:require(not (out/'products').exists(),'Unmanaged output');write(marker,contract)
        results=[];pairs=[];normals=[]
        for i,s in enumerate(plan['stages'],1):
            print(f'\n[STAGE {i}/{len(plan["stages"])}] {s["stage_id"]}',flush=True)
            fatal=False
            try:
                info,p,n=process_stage(a,plan,s,out);pairs+=p;normals+=n
            except (RuntimeError,OSError,ValueError,KeyError,subprocess.SubprocessError) as exc:
                info={'stage_id':s['stage_id'],'status':'FAIL','reason':str(exc)};print('[STAGE FAIL]',s['stage_id'],exc,flush=True)
                fatal=isinstance(exc,render.BlenderWorkerFailure)
            results.append(info);write(out/'reports/progress.json',{'attempted':i,'planned':312,'completed':sum(r['status']=='PASS' for r in results),'stages':[{k:v for k,v in r.items() if k!='canonical'} for r in results]})
            if fatal or (i==1 and info['status']!='PASS'):
                print('[FAIL FAST] Stopping after failed render worker or first stage; inspect log before resume.',flush=True)
                break
        complete=geometry_code==0 and len(results)==312 and all(r['status']=='PASS' for r in results)
        # Separate partially observable and unobservable errors; never label them normal.
        four=normals+[sample_from_pair(r) for r in pairs if r['four_class_eligible']]
        binary=[dict(n,binary_label='normal') for n in normals]+[dict(sample_from_pair(r),binary_label='error') for r in pairs if r['binary_error_candidate']]
        counts=collections.Counter(r['quality_status'] for r in pairs);split={'train':['31048','31066','31157','31161'],'validation':['31153'],'test_reserved_not_generated':['21005','31039']}
        report={'status':'PASS' if complete else 'INCOMPLETE','dataset_version':VERSION,'plan_sha256':plan['plan_sha256'],'manifest_complete':complete,'planned_stages':312,'successful_stages':sum(r['status']=='PASS' for r in results),'normal_stages':len({n['stage_id'] for n in normals}),'rendered_images':sum(r.get('images',0) for r in results),'max_planned_images':9984,'quality_counts':dict(counts),'four_class_counts':dict(collections.Counter(s['label'] for s in four)),'new_target_error_samples':sum(r['target_is_new'] and r['four_class_eligible'] for r in pairs),'canonical_full_coverage_stages':sum(r.get('canonical',{}).get('selection_status')=='FULL_COVERAGE' for r in results),'canonical_partial_coverage_stages':sum(r.get('canonical',{}).get('selection_status')=='PARTIAL_COVERAGE' for r in results),'eligible_error_states':sum(sum(r.get('eligible_errors',{}).values()) for r in results),'rendered_error_states':sum(r.get('rendered_errors',0) for r in results),'unique_usable_states':len({s['state_id'] for s in four}),'suggested_product_split':split,'geometry_exit_code':geometry_code,'stages':results}
        manifests=out/'manifests';write(manifests/'pairs.json',pairs);write(manifests/'partial_evidence.json',[r for r in pairs if r['quality_status']=='partial_evidence']);write(manifests/'abstain_candidates.json',[r for r in pairs if r['abstain_candidate']]);write(manifests/'canonical_views.json',[r['canonical'] for r in results if 'canonical' in r]);write(manifests/'judgement_samples.json' if complete else manifests/'judgement_samples_incomplete.json',four);write(manifests/'binary_samples.json' if complete else manifests/'binary_samples_incomplete.json',binary)
        if not complete:
            for name in ('judgement_samples.json','binary_samples.json'):(manifests/name).unlink(missing_ok=True)
        else:
            for name in ('judgement_samples_incomplete.json','binary_samples_incomplete.json'):(manifests/name).unlink(missing_ok=True)
        write(out/'reports/report.json',report);print(json.dumps({k:v for k,v in report.items() if k!='stages'},indent=2),flush=True)
        return 0 if complete else 1


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan-only',action='store_true');p.add_argument('--preflight-only',action='store_true');p.add_argument('--blender',type=Path,default=MAC_BLENDER if sys.platform=='darwin' else Path.home()/'blender/blender-4.2.1-linux-x64/blender');p.add_argument('--blenderproc',default='blenderproc');p.add_argument('--temp-dir',type=Path,default=Path('/tmp')/('lego_v32_'+str(os.getuid())));p.add_argument('--run-id',default=PROFILE+'_mac' if sys.platform=='darwin' else PROFILE);a=p.parse_args();require(re.fullmatch(r'full_v32_[A-Za-z0-9_-]+',a.run_id),'Use a dedicated full_v32 run ID')
    plan=make_plan()
    if a.plan_only:return 0
    a.blender=a.blender.expanduser().resolve();a.blenderproc=shutil.which(a.blenderproc);(mac_env if sys.platform=='darwin' else server_env)(a)
    if a.preflight_only:return 0
    with (RESULTS/'full_generation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # All 312 stages, no pilot gate. Independent stage failures are recorded; successful stages remain usable.
        code=subprocess.run([sys.executable,'-u',str(HERE/'build_geometry_v3.py'),'--plan',str(PLAN),'--blender',str(a.blender),'--stop-after','convert'],cwd=ROOT).returncode
        if code==130:return 130
        return render_all(a,plan,code)

if __name__=='__main__':
    try:sys.exit(main())
    except KeyboardInterrupt:print('[STOP] Re-run the same command to resume.',file=sys.stderr);sys.exit(130)
    except (OSError,RuntimeError,ValueError,KeyError,subprocess.SubprocessError) as exc:print('[FAIL]',exc,file=sys.stderr);sys.exit(1)
