"""Run with Blender 4.2.1 in background; load normal blend read-only."""
import bpy
import sys,json, argparse, zlib, struct
from pathlib import Path
from collections import Counter
from mathutils import Vector
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from canonical_v32 import camera,metrics,shortlist,select_views


def require(ok,msg):
    if not ok:raise RuntimeError(msg)


def save_png(path,img):
    h,w,_=img.shape
    def chunk(t,d):return struct.pack('!I',len(d))+t+d+struct.pack('!I',zlib.crc32(t+d)&0xffffffff)
    raw=b''.join(b'\0'+row.tobytes() for row in img)
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!2I5B',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b''))


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);j=json.loads(Path(a.job).read_text());out=Path(j['out']);s=j['stage'];cfg=j['config'];targets=s['new_instance_ids'];parts=json.loads(Path(j['parts']).read_text());expected={p['instance_id']:p for p in parts}
    require(bpy.app.version[:3]==(4,2,1),'Blender 4.2.1 required')
    scene=bpy.context.scene;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();groups={};corners=[]
    for o in scene.objects:
        if o.type!='MESH' or not len(o.data.vertices):continue
        uid=str(o.get('instance_id',''));require(uid in expected,'Unknown mesh ID '+o.name)
        q=expected[uid];require(str(o.get('part_id'))==q['part_id'] and str(o.get('color'))==str(q['color']),'Part metadata mismatch '+uid)
        require(np.allclose(o['ldraw_position'],q['position'],atol=1e-5) and np.allclose(o['ldraw_matrix'],np.asarray(q['matrix']).ravel(),atol=1e-5),'Logical transform mismatch '+uid)
        groups.setdefault(uid,[]).append(o);corners.extend(list(o.matrix_world@Vector(c)) for c in o.bound_box)
    require(set(groups)==set(expected) and set(targets)<=set(groups),'Instance set mismatch')
    for uid,objs in groups.items():
        require(sorted(int(o.get('component_index',0)) for o in objs)==list(range(len(objs))) and all(int(o.get('component_count',1))==len(objs) for o in objs),'Invalid component group '+uid)
    # Raycast the loaded normal scene. Transparent parts count as first geometric hit.
    def cast(cam,n,preview=False):
        inv=np.linalg.inv(np.array(cam['world_to_camera_opencv'])); k=np.asarray(cam['intrinsic_matrix']); origin=Vector(inv[:3,3]); kinv=np.linalg.inv(k); xy=(np.arange(n)+.5)*512/n-.5
        xx,yy=np.meshgrid(xy,xy);dirs=np.stack([xx,yy,np.ones_like(xx)],axis=-1)@kinv.T@inv[:3,:3].T;dirs/=np.linalg.norm(dirs,axis=-1,keepdims=True)
        counts=Counter();img=np.full((n,n,3),242,np.uint8) if preview else None
        for iy,row in enumerate(dirs):
            for ix,d in enumerate(row):
                hit,_,_,_,obj,_=scene.ray_cast(deps,origin,Vector(d))
                if hit:
                    uid=str(obj.get('instance_id',''));require(uid in groups,'Ray hit unrecognized object '+obj.name);counts[uid]+=1
                    if preview:img[iy,ix]=[215,100,48] if uid in targets else [120,136,151]
        return counts,img
    rows=[]
    for el in cfg['elevations']:
        for az in range(0,360,cfg['azimuth_step']):
            cam=camera(corners,az,el);counts,_=cast(cam,cfg['coarse_resolution']);r={'candidate_id':f'az{az:03d}_el{el:02d}','camera':cam,**metrics(counts,targets,cfg['coarse_resolution'],cfg['min_pixels_512'])};rows.append(r)
        print(f'[COARSE] {s["stage_id"]} elevation={el} candidates={len(rows)}',flush=True)
    refined=[]
    for r in shortlist(rows,targets,cfg['shortlist_top']):
        counts,img=cast(r['camera'],cfg['fine_resolution'],True);r={**r,**metrics(counts,targets,cfg['fine_resolution'],cfg['min_pixels_512'])};r['preview']=r['candidate_id']+'.png';save_png(out/r['preview'],img);refined.append(r)
        print(f'[REFINE] {r["candidate_id"]} coverage={len(r["covered"])}/{len(targets)} score={r["score"]:.3f}',flush=True)
    selected,uncovered=select_views(refined,targets,cfg['max_views']);result={'stage_id':s['stage_id'],'status':'PASS' if not uncovered else 'REVIEW_VISIBILITY','coarse_candidates':rows,'refined_candidates':refined,'selected_views':selected,'uncovered_instance_ids':uncovered,'target_count':len(targets),'covered_target_count':len(targets)-len(uncovered),'notes':'Visibility is sampled first-hit projected area; transparent parts treated as opaque. Not a guarantee of assembly correctness.'}
    (out/'view_result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print('[VIEW SELECTION DONE]',result['status'],flush=True)

if __name__=='__main__':main()
