#!/usr/bin/env python3
"""V3.2 step 2: rank normal-only canonical views, independent of geometry outputs."""
import argparse,fcntl,json,subprocess,sys,tempfile,shutil
from pathlib import Path
from build_v32_targets import ROOT,read,sha,digest,need,ident,atomic_write,verified_file,index_parts
WORKER=Path(__file__).with_name('v3')/'canonical_v32_worker.py'
COMMON=Path(__file__).with_name('v3')/'canonical_v32.py'
DEFAULT_BLENDER='~/blender/blender-4.2.1-macos-arm64/Blender.app/Contents/MacOS/Blender'
CONFIG={'azimuth_step':15,'elevations':[15,35,55,75],'coarse_resolution':96,'fine_resolution':256,'min_pixels_512':100,'shortlist_top':6,'max_views':3}


def validate_targets(t):
    need(t.get('status')=='PASS' and t.get('schema_version')==1,'Invalid target manifest')
    need(digest({k:v for k,v in t.items() if k!='targets_sha256'})==t['targets_sha256'],'Target manifest hash mismatch')
    stages=t['stages'];need(len(stages)==t['selected_stages']==t['ready_for_view_selection'] and len(stages)>0,'Incomplete geometry')
    need(sum(s['new_count'] for s in stages)==t['total_new_instances'],'Target count mismatch')
    seen=set()
    for s in stages:
        p,a=ident(s['product_id']),ident(s['assembly_id']);n=s['step'];sid=f'{p}/{a}/step_{n:03d}'
        need(sid==s['stage_id'] and sid not in seen and n>=1,'Invalid stage');seen.add(sid)
        need(s['workspace_relative_to_runs']==f'{ident(t["profile_id"])}/{p}/{a}','Invalid workspace')
        ids=list(index_parts(s['new_parts']));need(ids==s['new_instance_ids'] and len(ids)==s['new_count'] and ids and s['ready_for_view_selection'] and s['normal_blend'],'Invalid targets')
    return stages


def check_result(r,s):
    need(r['stage_id']==s['stage_id'] and r['status'] in ('PASS','REVIEW_VISIBILITY'),'Invalid result')
    ids=set(s['new_instance_ids']);covered=set().union(*(set(v['covered']) for v in r['selected_views']))
    need(bool(r['selected_views']) and len(r['selected_views'])<=CONFIG['max_views'] and covered<=ids and set(r['uncovered_instance_ids'])==ids-covered,'Coverage mismatch')
    need(r['covered_target_count']==len(covered) and r['target_count']==len(ids) and (r['status']=='PASS')==(covered==ids),'Result status mismatch')


def run(a):
    t=read(a.targets);stages=validate_targets(t);runs=a.runs_dir.expanduser().resolve();blender=a.blender.expanduser().resolve();need(blender.is_file(),'Blender executable missing')
    out=a.output_dir.expanduser().resolve();profile=t['profile_id'];contract={'targets_sha256':t['targets_sha256'],'config':CONFIG,'worker_sha256':sha(WORKER),'common_sha256':sha(COMMON),'runner_sha256':sha(Path(__file__))}
    out=out/(profile+'_'+digest(contract)[:12]);out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as l:
        fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        results=[]
        for s in stages:
            if a.assembly and s['product_id']+'/'+s['assembly_id']!=a.assembly or a.step is not None and s['step']!=a.step:continue
            work=(runs/s['workspace_relative_to_runs']).resolve();need(work.is_relative_to(runs),'Unsafe workspace');lock=runs/'.locks'/profile/s['product_id']/(s['assembly_id']+'.lock');need(lock.is_file(),'Geometry lock missing')
            dest=out/'stages'/s['stage_id'];log=out/'logs'/(s['stage_id']+'.log');log.parent.mkdir(parents=True,exist_ok=True)
            with lock.open('r') as g:
                fcntl.flock(g,fcntl.LOCK_SH|fcntl.LOCK_NB);state=read(work/'geometry_state.json');sig=state['signature'];need(sig['plan_sha256']==t['plan_sha256'] and sig['source_sha256']==s['source_sha256'] and sha(work/'input.mpd')==s['source_sha256'],'Geometry source mismatch')
                for key,task in [('current_parts',f'parts_{s["step"]:03d}'),('normal_blend',f'convert_{s["step"]:03d}_normal')]:
                    info=s[key];need(verified_file(work,state,task,work/info['path'])==info,'Geometry changed '+key)
                if dest.exists():
                    complete=read(dest/'complete.json');need(complete['contract']==contract,'Stage contract changed')
                    for rel,h in complete['files'].items():
                        p=dest/rel;need(p.resolve().is_relative_to(dest.resolve()) and sha(p)==h,'Completed output changed '+rel)
                    r=read(dest/'view_result.json');check_result(r,s);print('[SKIP]',s['stage_id'],flush=True)
                else:
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    with tempfile.TemporaryDirectory(prefix='.canonical_',dir=dest.parent) as tmp:
                        tmp=Path(tmp);job=tmp/'job.json';atomic_write(job,{'out':str(tmp),'parts':str(work/s['current_parts']['path']),'stage':s,'config':CONFIG})
                        cmd=[str(blender),'-b',str(work/s['normal_blend']['path']),'--python-exit-code','1','--python',str(WORKER),'--','--job',str(job)]
                        with log.open('a') as f:
                            proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
                            try:
                                for line in proc.stdout:print(line,end='',flush=True);f.write(line);f.flush()
                                need(proc.wait()==0,'Blender failed; log '+str(log))
                            finally:
                                if proc.poll() is None:proc.terminate();proc.wait()
                        r=read(tmp/'view_result.json');check_result(r,s);job.unlink();atomic_write(tmp/'complete.json',{'contract':contract,'files':{p.name:sha(p) for p in tmp.iterdir() if p.is_file()}});tmp.rename(dest)
                results.append({'stage_id':s['stage_id'],'status':r['status'],'target_count':r['target_count'],'covered_target_count':r['covered_target_count'],'uncovered_instance_ids':r['uncovered_instance_ids'],'selected_views':[{**v,'preview':str((dest/v['preview']).relative_to(out))} for v in r['selected_views']]})
        need(bool(results),'No matching stage');report={'status':'PASS' if all(r['status']=='PASS' for r in results) else 'REVIEW_VISIBILITY','scope':'candidate angles, pending human visual approval','contract':contract,'selected_stages':len(results),'complete':len(results)==len(stages),'target_count':sum(r['target_count'] for r in results),'covered_target_count':sum(r['covered_target_count'] for r in results),'stages':results}
        key=digest([r['stage_id'] for r in results])[:12];path=out/f'view_candidates_{key}.json';atomic_write(path,report);print(json.dumps({k:v for k,v in report.items() if k not in ('stages','contract')},indent=2));print('Saved:',path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--targets',type=Path,default=ROOT/'results/v32_canonical/pilot_v3_targets.json');p.add_argument('--runs-dir',type=Path,default=ROOT/'runs/v3_geometry');p.add_argument('--output-dir',type=Path,default=ROOT/'results/v32_canonical/view_selection');p.add_argument('--blender',type=Path,default=Path(DEFAULT_BLENDER));p.add_argument('--assembly');p.add_argument('--step',type=int);a=p.parse_args()
    try:run(a)
    except (ValueError,OSError,KeyError,RuntimeError) as e:print('[FAIL]',e,file=sys.stderr);return 1
    return 0

if __name__=='__main__':sys.exit(main())
