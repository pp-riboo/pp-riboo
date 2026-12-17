"""Render only additional normal references for existing pilot query images."""
import argparse, contextlib, fcntl, hashlib, json, shutil, subprocess, sys, tempfile
from pathlib import Path
from collections import defaultdict, Counter
from types import SimpleNamespace
from v3.render_common import read, write, sha, digest, require
from v3.pose_probe import perturb_frame
from build_render_v3 import verify_geometry, verify_sample, ident
ROOT=Path(__file__).resolve().parents[1]
WORKER=ROOT/'scripts/v3/render_pose_probe_worker.py'

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plan',type=Path,default=ROOT/'results/v3_planning/pilot_v3_plan.json')
    ap.add_argument('--manifest',type=Path,default=ROOT/'dataset/v3_render/pilot_v3/manifests/pairs_5961dcbacd9a.json')
    ap.add_argument('--run-id',default='pilot_v3');ap.add_argument('--anchors-per-stage',type=int,default=1)
    ap.add_argument('--angles',nargs='+',type=float,default=[2,5,10,15]);ap.add_argument('--assembly',action='append');ap.add_argument('--step',type=int)
    ap.add_argument('--blenderproc',default='blenderproc');ap.add_argument('--dry-run',action='store_true');a=ap.parse_args()
    require(a.anchors_per_stage>0 and len(set(a.angles))==len(a.angles) and all(0<x<90 for x in a.angles),'Invalid probe settings')
    manifest=a.manifest.resolve();pilot=manifest.parent.parent;out=ROOT/'dataset/v3_pose_probe'/ident(a.run_id)
    plan=read(a.plan);h=plan.pop('plan_sha256');require(digest(plan)==h and plan['status']=='PLAN_ONLY','Invalid plan');plan['plan_sha256']=h
    rows=read(manifest);require(len(rows)==len({r['pair_id'] for r in rows}),'Duplicate pairs')
    grouped=defaultdict(lambda:defaultdict(list))
    for r in rows:
        if r['quality_status']=='usable_candidate' and (not a.assembly or r['stage_id'].rsplit('/',1)[0] in a.assembly) and (a.step is None or r['step']==a.step): grouped[r['stage_id']][r['view_id']].append(r)
    stages={s['stage_id']:s for s in plan['stages']};require(grouped and set(grouped)<=set(stages),'No selected stages or unknown stage')
    bp=shutil.which(a.blenderproc);require(a.dry_run or bp,'BlenderProc executable missing')
    def rel(p):return str(Path(p).resolve().relative_to(ROOT))
    def check_file(base,name,files):
        p=(base/name).resolve();require(p.is_relative_to(base.resolve()) and p.is_file() and files.get(name)==sha(p),'Pilot output changed: '+str(p));return p
    all_rows=[];summary=[]
    with contextlib.ExitStack() as stack:
        lock=stack.enter_context((pilot/'render.lock').open('a'));fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        if not a.dry_run:
            out.mkdir(parents=True,exist_ok=True);lock=stack.enter_context((out/'probe.lock').open('a'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for stage_id,byview in sorted(grouped.items()):
            stage=stages[stage_id];prod=ident(stage['product_id']);assembly=ident(stage['assembly_id']);profile=ident(plan['profile']['profile_id']);runs=ROOT/'runs/v3_geometry';work=(runs/profile/prod/assembly).resolve()
            with (runs/'.locks'/profile/prod/(assembly+'.lock')).open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
                parts,blend,labels,_,_=verify_geometry(work,plan,stage);part_rows=read(parts)
                base=pilot/'products'/stage_id/'normal';done=read(base/'complete.json');require(done['signature']['plan_sha256']==h,'Pilot plan mismatch')
                frames=read(check_file(base,'frames.json',done['files']))['frames'];byid={f['view_id']:f for f in frames}
                # deterministic first usable view, not a maximization of observed accuracy
                anchors=sorted(byview)[:a.anchors_per_stage];new_frames=[];stage_rows=[]
                for v in anchors:
                    f=byid[v];key=v.rsplit('/',1)[-1];direction=int(hashlib.sha256(v.encode()).hexdigest()[:8],16)%360
                    for angle in [0]+sorted(a.angles):
                        ff=f if angle==0 else perturb_frame(f,angle,direction)
                        if angle: new_frames.append(ff)
                        rp=base/'reference'/key if not angle else out/'products'/stage_id/'reference'/ff['view_id'].rsplit('/',1)[-1]
                        for row in byview[v]:
                            nr={k:row[k] for k in ('pair_id','stage_id','error_type','view_id','quality_status')}
                            for k in ('normal_query_dir','error_query_dir','expected_mask_path','actual_mask_path','correction_mask_path'):nr[k]=rel(pilot/row[k])
                            nr.update(reference_dir=rel(rp),requested_angle_deg=angle,reference_view=ff['view_id'],direction_deg=direction);stage_rows.append(nr)
                    for role in ('reference','normal_query'):
                        for name in ('rgb.png','annotation.json','depth.npy','instance_mask.png','object_mask.png'):check_file(base,f'{role}/{key}/{name}',done['files'])
                print(f'[POSE PLAN] {stage_id} anchors={len(anchors)} extra_refs={len(new_frames)} comparisons={len(stage_rows)}',flush=True)
                dest=out/'products'/stage_id
                signature={'plan':h,'manifest':sha(manifest),'frames':new_frames,'blend':sha(blend),'parts':sha(parts),'worker':sha(WORKER),'common':sha(ROOT/'scripts/v3/render_common.py'),'runner':sha(__file__),'pose':sha(ROOT/'scripts/v3/pose_probe.py')}
                def validate(folder):
                    files={}
                    for f in new_frames:
                        key=f['view_id'].rsplit('/',1)[-1];p=folder/'reference'/key
                        verify_sample(p,stage,'reference',f['view_id'],part_rows,None,f,plan['profile'])
                        for n in ('rgb.png','annotation.json','depth.npy','instance_mask.png','object_mask.png'):files[f'reference/{key}/{n}']=sha(p/n)
                    return files
                if not a.dry_run:
                    if dest.exists():
                        old=read(dest/'complete.json');require(old['signature']==signature and old['files']==validate(dest),'Probe output changed; use new --run-id');print('[SKIP]',stage_id,flush=True)
                    else:
                        dest.parent.mkdir(parents=True,exist_ok=True);temp=Path(tempfile.mkdtemp(prefix='.probe_',dir=dest.parent));data=temp/'data'
                        try:
                            write(temp/'frames.json',{'frames':new_frames});write(temp/'job.json',{'stage':stage,'profile':plan['profile'],'case':'normal','parts':str(parts),'blend':str(blend),'label':None,'frames':str(temp/'frames.json'),'output':str(data)})
                            log=out/'logs'/stage_id/'reference.log';log.parent.mkdir(parents=True,exist_ok=True)
                            with log.open('a') as lf:
                                subprocess.run([bp,'run',str(WORKER),'--job',str(temp/'job.json')],cwd=ROOT,stdout=lf,stderr=subprocess.STDOUT,check=True)
                            files=validate(data);write(data/'complete.json',{'signature':signature,'files':files});data.rename(dest);shutil.rmtree(temp)
                        except BaseException:
                            print('[RECOVERY]',temp,flush=True);raise
                    print('[POSE PASS]',stage_id,flush=True)
                all_rows.extend(stage_rows);summary.append({'stage_id':stage_id,'anchors':len(anchors),'extra_refs':len(new_frames),'comparisons':len(stage_rows)})
        report={'status':'PLAN_ONLY' if a.dry_run else 'PASS','stages':summary,'extra_refs':sum(s['extra_refs'] for s in summary),'comparisons':len(all_rows)}
        if not a.dry_run:
            selection=digest({'stages':sorted(grouped),'anchors':a.anchors_per_stage,'angles':sorted(a.angles)})[:12];path=out/f'probe_manifest_{selection}.json';write(path,all_rows);print('Manifest:',path,flush=True)
        print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
