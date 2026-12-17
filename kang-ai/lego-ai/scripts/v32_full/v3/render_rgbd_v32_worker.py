import blenderproc as bproc
import bpy
import os
from mathutils import Matrix
import argparse
import sys
from pathlib import Path
from mathutils import Vector
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))
from render_v32_common import *
from collections import Counter

p=argparse.ArgumentParser();p.add_argument('--job',required=True);args=p.parse_args()
j=read(args.job);out=Path(j['output']);out.mkdir(parents=True,exist_ok=True)
require(bpy.app.version[:3]==(4,2,1),'Blender 4.2.1 required')
parts=read(j['parts']); label=read(j['label']) if j['label'] else None
idx={p['instance_id']:i+1 for i,p in enumerate(parts)}
require(len(idx)==len(parts) and len(parts)<65536,'Invalid logical IDs')
expected={p['instance_id']:dict(p) for p in parts}
if label:
    target=label['instance_id']
    if label['error_type']=='missing': del expected[target]
    else: expected[target].update(label['modified_transform'])
bproc.init()
from full_safety import configure_optix, configure_metal, apply_error_transform

def check_device(check_only=False):
    backend=os.environ['LEGO_FULL_BACKEND']
    if backend=='METAL':
        require(sys.platform=='darwin','Metal worker requires macOS')
        return configure_metal(bpy,os.environ['LEGO_FULL_METAL_ID'],check_only)
    require(backend=='OPTIX' and sys.platform.startswith('linux'),'Invalid render backend')
    return configure_optix(bpy,os.environ['LEGO_FULL_GPU_PCI'],check_only)
check_device()
loaded=bproc.loader.load_blend(j['blend'],obj_types=['mesh']);objects=[o.blender_obj for o in loaded if len(o.blender_obj.data.vertices)>0]
bpy.context.view_layer.update()
# Each case loads the same independently verified normal BLEND. Apply only the label's logical delta.
if label:
    objects=apply_error_transform(bpy, objects, parts, label, Matrix)
bpy.context.view_layer.update()
groups={}
for obj in objects:
    uid=str(obj['instance_id']);require(uid in expected,'Unexpected instance '+uid)
    require(str(obj['part_id'])==expected[uid]['part_id'] and str(obj['color'])==str(expected[uid]['color']),'Part metadata mismatch '+uid)
    require(np.allclose(obj['ldraw_position'],expected[uid]['position'],atol=1e-5) and np.allclose(obj['ldraw_matrix'],np.asarray(expected[uid]['matrix']).reshape(-1),atol=1e-5),'Logical transform mismatch '+uid)
    obj['lego_index']=idx[uid];groups.setdefault(uid,[]).append(obj)
require(set(groups)==set(expected),'Logical instance set mismatch')
metadata={}
for uid,objs in groups.items():
    objs.sort(key=lambda o:int(o.get('component_index',0)))
    require([int(o.get('component_index',0)) for o in objs]==list(range(len(objs))) and all(int(o.get('component_count',1))==len(objs) for o in objs),'Invalid component group '+uid)
    q=expected[uid];components=[]
    for o in objs:
        components.append({'component_index':int(o.get('component_index',0)),'part_id':str(o.get('component_part_id',q['part_id'])),'color':str(o.get('component_color',q['color'])),'world_matrix':np.asarray(o.matrix_world).tolist()})
    metadata[idx[uid]]={'instance_id':uid,'part_id':q['part_id'],'color':str(q['color']),'is_error':bool(label and label['instance_id']==uid),'world_matrix':logical_matrix(q).tolist(),'ldraw_position':q['position'],'ldraw_matrix':np.asarray(q['matrix']).reshape(-1).tolist(),'components':components}
print(f'[MODEL] logical={len(groups)} meshes={len(objects)}',flush=True)
if label:
    frames=read(j['frames'])['frames']
else:
    corners=[list(o.matrix_world@Vector(c)) for o in objects for c in o.bound_box]
    frames=build_frames_v32(corners,j['stage'],j['profile'],j['views'])
    write(out/'frames.json',{'frames':frames})
# Set up a fixed floor and three animated area lights. One camera K for the whole batch.
first=frames[0];center=np.asarray(first['center']);radius=first['radius'];n=j['profile']['resolution']
bpy.ops.mesh.primitive_plane_add(size=radius*40,location=(*center[:2],first['query_environment']['floor_z']))
floor=bpy.context.object;floor.name='DatasetBackground';floor['lego_index']=0
mat=bpy.data.materials.new('DatasetBackgroundMaterial');mat.use_nodes=True;floor.data.materials.append(mat)
bsdf=mat.node_tree.nodes.get('Principled BSDF');nodes=mat.node_tree.nodes;links=mat.node_tree.links
noise=nodes.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=8/max(radius,.005);noise.inputs['Detail'].default_value=2.
geo=nodes.new('ShaderNodeNewGeometry');links.new(geo.outputs['Position'],noise.inputs['Vector'])
mix=nodes.new('ShaderNodeMixRGB');links.new(noise.outputs['Fac'],mix.inputs[0]);links.new(mix.outputs[0],bsdf.inputs['Base Color']);socket=mix.inputs[1];socket_b=mix.inputs[2];rough=bsdf.inputs['Roughness']
bproc.renderer.set_world_background([.5,.5,.5],strength=.12)
lights=[]
for i in range(3):
    ld=bpy.data.lights.new(f'AreaLight_{i}',type='AREA');o=bpy.data.objects.new(f'AreaLight_{i}',ld);bpy.context.collection.objects.link(o);ld.shape='DISK';lights.append(o)
bproc.camera.set_intrinsics_from_K_matrix(np.asarray(first['camera']['intrinsic_matrix']),n,n,clip_start=.0001,clip_end=100)
scene=bpy.context.scene;scene.render.use_persistent_data=True;scene.view_settings.view_transform='AgX';scene.view_settings.exposure=0;scene.view_settings.gamma=1
scene.cycles.seed=int(j['stage']['geometry_seed']%2147483647);scene.cycles.use_animated_seed=False
bproc.renderer.set_max_amount_of_samples(j['profile']['samples']);bproc.renderer.set_output_format(file_format='PNG',color_depth=8)
render_frames=[]
for f in frames:
    roles=['error_query'] if label else ['reference','normal_query']
    for role in roles:
        i=len(render_frames);env=f['reference_environment' if role=='reference' else 'query_environment'];camera=f['reference_camera' if role=='reference' else 'camera']
        require(camera['intrinsic_matrix']==first['camera']['intrinsic_matrix'],'Varying K unsupported in this worker')
        bproc.camera.add_camera_pose(np.asarray(camera['camera_to_world_blender']),frame=i)
        socket.default_value=(*env['background_color'],1.);socket.keyframe_insert(data_path='default_value',frame=i)
        socket_b.default_value=(*env['floor_color_b'],1.);socket_b.keyframe_insert(data_path='default_value',frame=i);rough.default_value=env['floor_roughness'];rough.keyframe_insert(data_path='default_value',frame=i)
        for o,l in zip(lights,env['lights']):
            o.location=l['location'];o.rotation_euler=(Vector(center.tolist())-o.location).to_track_quat('-Z','Y').to_euler()
            o.keyframe_insert(data_path='location',frame=i);o.keyframe_insert(data_path='rotation_euler',frame=i)
            o.data.energy=l['energy'];o.data.color=l['color'];o.data.size=l['size']
            for prop in ('energy','color','size'):o.data.keyframe_insert(data_path=prop,frame=i)
        render_frames.append((f,role,env))
scene.frame_set(0);bpy.context.view_layer.update()
bproc.renderer.enable_depth_output(activate_antialiasing=False)
bproc.renderer.enable_segmentation_output(map_by=['lego_index'],default_values={'lego_index':0})
print(f'[RENDER START] {len(render_frames)} frames',flush=True)
data=bproc.renderer.render()
check_device(check_only=True)
require(all(k in data for k in ('colors','depth','lego_index_segmaps')),'Missing render outputs: '+str(list(data)))
require(all(len(data[k])==len(render_frames) for k in ('colors','depth','lego_index_segmaps')),'Render frame count mismatch')
# Independently ray-cast a deterministic sample of interior mask pixels to validate Z-depth and K/pose.
def depth_check(seg,depth,camera):
    good=seg>0
    interior=np.zeros_like(good);interior[1:-1,1:-1]=good[1:-1,1:-1] & (seg[1:-1,1:-1]==seg[:-2,1:-1]) & (seg[1:-1,1:-1]==seg[2:,1:-1]) & (seg[1:-1,1:-1]==seg[1:-1,:-2]) & (seg[1:-1,1:-1]==seg[1:-1,2:])
    yy,xx=np.where(interior);rng=np.random.default_rng(42);order=rng.permutation(len(xx))[:128];k=np.asarray(camera['intrinsic_matrix']);w=np.asarray(camera['world_to_camera_opencv']);inv=np.linalg.inv(w);origin=Vector(inv[:3,3]);deps=bpy.context.evaluated_depsgraph_get();errors=[];mismatch=0
    for t in order:
        x,y=int(xx[t]),int(yy[t]);direction=Vector(inv[:3,:3]@np.linalg.solve(k,[x,y,1.]));direction.normalize()
        hit,loc,_,_,obj,_=scene.ray_cast(deps,origin,direction)
        if not hit or int(obj.get('lego_index',0))!=int(seg[y,x]): mismatch+=1;continue
        z=float((w@np.r_[list(loc),1.])[2]);errors.append(abs(float(depth[y,x])-z)/max(z,1e-8))
    # Transparent panels and occlusion edges can differ between render passes and geometric raycasts.
    require(len(errors)>=min(16,len(order)) and len(errors)>0,'Insufficient depth raycast correspondences')
    med=float(np.median(errors));p90=float(np.percentile(errors,90));require(med<.005 and p90<.02,f'Z depth validation failed median={med} p90={p90}')
    require(mismatch/max(len(order),1)<.25,'Excessive mask/raycast disagreement')
    return {'sampled':len(order),'matched':len(errors),'mask_mismatch':mismatch,'median_relative_z_error':med,'p90_relative_z_error':p90,'status':'PASS'}
for i,(f,role,env) in enumerate(render_frames):
    scene.frame_set(i);bpy.context.view_layer.update()
    camera=f['reference_camera' if role=='reference' else 'camera']
    actual=np.asarray(scene.camera.matrix_world);require(np.allclose(actual,camera['camera_to_world_blender'],atol=1e-5),'Camera animation mismatch')
    actual_k=bproc.camera.get_intrinsics_as_K_matrix();require(np.allclose(actual_k,camera['intrinsic_matrix'],atol=1e-3),'Camera K mismatch')
    require(np.allclose(socket.default_value,(*env['background_color'],1.),atol=1e-5),'Environment animation mismatch');require(np.allclose(socket_b.default_value,(*env['floor_color_b'],1.),atol=1e-5) and np.isclose(rough.default_value,env['floor_roughness'],atol=1e-5),'Floor texture animation mismatch')
    for o,l in zip(lights,env['lights']):
        require(np.allclose(o.location,l['location'],atol=1e-5) and np.allclose(o.data.color,l['color'],atol=1e-5) and np.isclose(o.data.energy,l['energy'],rtol=1e-5,atol=1e-7),'Light animation mismatch')
    rgb=np.asarray(data['colors'][i])[:,:,:3].astype(np.uint8);raw=np.asarray(data['lego_index_segmaps'][i]);depth=np.asarray(data['depth'][i],dtype=np.float32).copy()
    fg=validate_arrays(rgb,raw,depth,metadata,n);seg=raw.astype(np.uint16);check=depth_check(seg,depth,camera);depth[~fg]=np.nan
    view=f['view_id'].rsplit('/',1)[-1];dest=out/role/view;dest.mkdir(parents=True,exist_ok=True)
    Image.fromarray(rgb).save(dest/'rgb_clean.png');Image.fromarray(augment_rgb(rgb,env)).save(dest/'rgb.png');Image.fromarray(seg).save(dest/'instance_mask.png');Image.fromarray(fg.astype(np.uint8)*255).save(dest/'object_mask.png');np.save(dest/'depth.npy',depth,allow_pickle=False)
    if label:
        mask=seg==idx[label['instance_id']];Image.fromarray(mask.astype(np.uint8)*255).save(dest/'target_mask.png')
    else:mask=None
    rows=[];counts=np.bincount(seg.ravel(),minlength=len(idx)+1)
    for mid,m in metadata.items():
        pixels=int(counts[mid]);rows.append({'mask_id':mid,**m,'visible_pixels':pixels,'visible':pixels>0,'bbox_xywh':bbox(seg==mid) if pixels else None})
    annotation={'schema_version':3,'product_id':j['stage']['product_id'],'submodel':j['stage']['assembly_id'],'stage_id':j['stage']['stage_id'],'target_step':j['stage']['step'],'state_id':j['stage']['stage_id']+'/'+(j['case'] if label else 'normal'),'sample_id':f['view_id']+'/'+(j['case'] if label else role),'view_id':f['view_id'],'variant':role,'error_type':label['error_type'] if label else 'normal','resolution':[n,n],'camera':camera,'environment':env,'pair_angle_deg':f['pair_angle_deg'],'dataset_version':VERSION,'depth':{'dtype':'float32','units':'m','definition':'camera_z','invalid':'nan','valid_region':'object_mask','raycast_check':check},'instance_id_mapping':{v:k for k,v in idx.items()},'parts':rows,'object_bbox_xywh':bbox(fg),'source_error_label':label,'target_instance_id':label['instance_id'] if label else None,'target_mask_id':idx[label['instance_id']] if label else None,'target_visible_pixels':int(mask.sum()) if label else None,'target_bbox_xywh':bbox(mask) if label else None}
    write(dest/'annotation.json',annotation);print(f'[SAVED] {role}/{view} Z median={check["median_relative_z_error"]:.6f}',flush=True)
print('[WORKER PASS]',flush=True)
