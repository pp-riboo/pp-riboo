#!/usr/bin/env python3
"""Step 3: verified, read-only canonical angle visual review. Never approves angles."""
import argparse,fcntl,json,subprocess,sys,tempfile,shutil,math
from pathlib import Path
from PIL import Image,ImageDraw
from build_v32_targets import ROOT,read,sha,digest,need,atomic_write,verified_file,index_parts
from build_v32_views import validate_targets,check_result,DEFAULT_BLENDER
WORKER=ROOT/'scripts/v3/canonical_v32_review_worker.py'


def inside(root,rel):
    p=(root/rel).resolve();need(p.is_relative_to(root.resolve()),'Path escapes root');return p


def validate_report(report,t):
    stages=validate_targets(t);by={s['stage_id']:s for s in stages}
    need(report['complete'] is True and report['contract']['targets_sha256']==t['targets_sha256'],'Incomplete or mismatched report')
    rows=report['stages'];need(len(rows)==report['selected_stages']==len(by) and {r['stage_id'] for r in rows}==set(by),'Stage set mismatch')
    for r in rows:check_result(r,by[r['stage_id']])
    need(report['target_count']==sum(r['target_count'] for r in rows) and report['covered_target_count']==sum(r['covered_target_count'] for r in rows),'Total coverage mismatch')
    return by


def check_camera(c):
    import numpy as np
    k=np.asarray(c['intrinsic_matrix']);m=np.asarray(c['camera_to_world_blender']);w=np.asarray(c['world_to_camera_blender']);cv=np.asarray(c['world_to_camera_opencv'])
    need(c['resolution']==[512,512] and np.allclose(k,[[563.2,0,255.5],[0,563.2,255.5],[0,0,1]],atol=1e-6),'Unsupported camera intrinsics')
    need(m.shape==w.shape==cv.shape==(4,4) and np.isfinite(m).all() and np.allclose(m@w,np.eye(4),atol=1e-6) and np.allclose(cv,np.diag([1,-1,-1,1])@w,atol=1e-6),'Inconsistent camera matrices')
    need(np.allclose(m[:3,:3].T@m[:3,:3],np.eye(3),atol=1e-6) and abs(np.linalg.det(m[:3,:3])-1)<1e-6,'Invalid camera rotation')


def composite(rgb,mask):
    with Image.open(rgb) as im:
        need(im.size==(512,512),'Bad RGB size');im=im.convert('RGBA');bg=Image.new('RGBA',im.size,(242,242,242,255));bg.alpha_composite(im);a=bg.convert('RGB').resize((256,256),Image.Resampling.LANCZOS)
    with Image.open(mask) as im:b=im.convert('RGB').resize((256,256),Image.Resampling.NEAREST)
    return a,b


def sheet(rows,out):
    width=1080;cellw=540;cellh=320;im=Image.new('RGB',(width,cellh*math.ceil(len(rows)/2)+36),'#ffffff');d=ImageDraw.Draw(im);d.text((12,10),'V3.2  |  Canonical view review  |  RGB (left), target visibility (right)',fill='#202020')
    for i,r in enumerate(rows):
        x=(i%2)*cellw;y=36+(i//2)*cellh
        a,b=composite(out/r['rgb'],out/r['mask']);im.paste(a,(x+8,y+38));im.paste(b,(x+272,y+38));d.text((x+8,y+3),r['stage_id']+'  '+r['candidate_id'],fill='#202020');d.text((x+8,y+19),r['status']+'  '+str(r['covered'])+'/'+str(r['target_count'])+' visible targets',fill='#983f25' if r['status']!='PASS' else '#20553e');d.text((x+8,y+300),'RGB preview | orange = new parts in geometric mask',fill='#555555')
    im.save(out/'review_sheet.png')


def run(a):
    t=read(a.targets);report=read(a.report);by=validate_report(report,t);source=a.report.resolve().parent;runs=a.runs_dir.resolve();blender=a.blender.expanduser().resolve();need(blender.is_file(),'Blender executable not found')
    contract={'targets_sha256':t['targets_sha256'],'report_sha256':sha(a.report),'runner_sha256':sha(Path(__file__)),'worker_sha256':sha(WORKER)};dest=a.output_dir.resolve()/(t['profile_id']+'_'+digest(contract)[:12]);dest.parent.mkdir(parents=True,exist_ok=True)
    with (dest.parent/(dest.name+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if dest.exists():
            old=read(dest/'complete.json');need(old['contract']==contract,'Review contract mismatch')
            for rel,h in old['files'].items():need(sha(inside(dest,rel))==h,'Review output changed: '+rel)
            print('[SKIP] Verified existing review:',dest/'review_sheet.png');return
        with tempfile.TemporaryDirectory(prefix='.review_',dir=dest.parent) as tmp:
            out=Path(tmp);rows=[]
            for r in report['stages']:
                s=by[r['stage_id']];stage_dir=inside(source,'stages/'+s['stage_id']);complete=read(stage_dir/'complete.json');need(complete['contract']==report['contract'],'Selection contract mismatch')
                for rel,h in complete['files'].items():need(sha(inside(stage_dir,rel))==h,'Selection output changed: '+rel)
                vr=read(stage_dir/'view_result.json');check_result(vr,s);need(vr['status']==r['status'],'Selection status mismatch')
                expected=[{**v,'preview':str((stage_dir/v['preview']).relative_to(source))} for v in vr['selected_views']];need(expected==r['selected_views'],'Selected view differs from verified stage')
                work=inside(runs,s['workspace_relative_to_runs']);gl=runs/'.locks'/t['profile_id']/s['product_id']/(s['assembly_id']+'.lock');need(gl.is_file(),'Missing geometry lock')
                with gl.open('r') as g:
                    fcntl.flock(g,fcntl.LOCK_SH|fcntl.LOCK_NB);state=read(work/'geometry_state.json');need(state['signature']['plan_sha256']==t['plan_sha256'] and state['signature']['source_sha256']==s['source_sha256'] and sha(work/'input.mpd')==s['source_sha256'],'Geometry changed')
                    for key,task in [('current_parts',f'parts_{s["step"]:03d}'),('normal_blend',f'convert_{s["step"]:03d}_normal')]:
                        info=s[key];need(verified_file(work,state,task,work/info['path'])==info,'Geometry output changed')
                    ids=list(index_parts(read(work/s['current_parts']['path'])))
                    for v in r['selected_views']:
                        check_camera(v['camera']);base=inside(out,s['stage_id']+'/'+v['candidate_id']);base.mkdir(parents=True,exist_ok=True);rgb=base/'rgb.png';mask=base/'visibility.png';shutil.copyfile(inside(source,v['preview']),mask);job=base/'job.json';atomic_write(job,{'camera':v['camera'],'output':str(rgb),'instance_ids':ids});log=base/'render.log'
                        print('[REVIEW]',s['stage_id'],v['candidate_id'],flush=True)
                        with log.open('w') as f:proc=subprocess.run([str(blender),'-b',str(work/s['normal_blend']['path']),'--python-exit-code','1','--python',str(WORKER),'--',str(job)],stdout=f,stderr=subprocess.STDOUT)
                        if proc.returncode!=0 or not rgb.is_file():
                            # Preserve failure details outside temporary output.
                            failed=dest.parent/(dest.name+'_failure.log');shutil.copyfile(log,failed);raise RuntimeError('Preview failed; log '+str(failed))
                        job.unlink();composite(rgb,mask);rows.append({'stage_id':s['stage_id'],'candidate_id':v['candidate_id'],'camera':v['camera'],'status':r['status'],'covered':len(v['covered']),'target_count':r['target_count'],'uncovered_instance_ids':r['uncovered_instance_ids'],'rgb':str(rgb.relative_to(out)),'mask':str(mask.relative_to(out)),'approval':'PENDING'})
            sheet(rows,out);atomic_write(out/'review.json',{'status':'PENDING_VISUAL_REVIEW','contract':contract,'stages':len(by),'views':len(rows),'rows':rows});atomic_write(out/'complete.json',{'contract':contract,'files':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}});out.rename(dest)
        print('[REVIEW READY]',dest/'review_sheet.png');print('Review manifest:',dest/'review.json')


def main():
    p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True);p.add_argument('--targets',type=Path,default=ROOT/'results/v32_canonical/pilot_v3_targets.json');p.add_argument('--runs-dir',type=Path,default=ROOT/'runs/v3_geometry');p.add_argument('--output-dir',type=Path,default=ROOT/'results/v32_canonical/visual_review');p.add_argument('--blender',type=Path,default=Path(DEFAULT_BLENDER));a=p.parse_args()
    try:run(a)
    except (ValueError,OSError,RuntimeError,KeyError) as e:print('[FAIL]',e,file=sys.stderr);return 1
    return 0
if __name__=='__main__':sys.exit(main())
