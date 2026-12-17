import bpy, mathutils, json, numpy as np
from pathlib import Path
import sys
base=Path(__file__).resolve().parent
bpy.ops.wm.read_factory_settings(use_empty=True)
s=bpy.context.scene
s.render.engine='CYCLES'
p=bpy.context.preferences.addons['cycles'].preferences
import os, re
if tuple(bpy.app.version[:3]) != (4,2,1):
    raise RuntimeError("Expected Blender 4.2.1")
pci=os.environ["RIBOO_RENDER_PCI"]
uid=os.environ["RIBOO_GPU_UUID"]
if not re.fullmatch(r"[a-f0-9]{2}:[a-f0-9]{2}",pci) or not uid.startswith("GPU-") or os.environ.get("CUDA_VISIBLE_DEVICES")!=uid:
    raise RuntimeError("Invalid requested GPU")
p.compute_device_type="OPTIX"
p.refresh_devices()
devices=list(p.devices)
matched=[d for d in devices if d.type=="OPTIX" and re.search(":"+re.escape(pci)+r"(?:[.]0)?(?:_|$)",d.id.lower())]
if len(matched)!=1:
    raise RuntimeError("Missing or ambiguous OptiX match: "+str([(d.type,d.id) for d in devices]))
for dev in devices:
    dev.use=dev.id==matched[0].id
if [d.id for d in devices if d.use]!=[matched[0].id]:
    raise RuntimeError("Unexpected render device selection")
s.cycles.device='GPU';s.cycles.samples=10;s.cycles.use_denoising=True;s.cycles.denoiser='OPTIX'
s.cycles.max_bounces=3;s.render.resolution_x=s.render.resolution_y=512;s.render.resolution_percentage=100
s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB'
s.world=bpy.data.worlds.new('sky');s.world.use_nodes=True
bg=s.world.node_tree.nodes.get('Background')
bg.inputs[0].default_value=(.85,.88,.93,1);bg.inputs[1].default_value=.68
def add(obj):
    s.collection.objects.link(obj);return obj
cam=add(bpy.data.objects.new('camera',bpy.data.cameras.new('lens')))
s.camera=cam;cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.clip_start=.002
light=add(bpy.data.objects.new('light',bpy.data.lights.new('area','AREA')))
light.data.energy=46;light.data.size=1.35
def mat(col):
    name=str(col)
    if name in bpy.data.materials:return bpy.data.materials[name]
    m=bpy.data.materials.new(name);m.use_nodes=True
    b=m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value=tuple((np.array(col)/255)**2.2)+(1.,)
    b.inputs['Roughness'].default_value=.32
    return m

def scene_mesh(g,keep):
    mesh=bpy.data.meshes.new('part')
    pts=g['x'][g['t'][keep]].reshape(-1,3)
    mesh.from_pydata(pts.tolist(),[],np.arange(len(pts)).reshape(-1,3).tolist())
    colors,idx=np.unique(g['color'][keep].astype('uint8'),axis=0,return_inverse=True)
    for col in colors:mesh.materials.append(mat(col.tolist()))
    mesh.polygons.foreach_set('material_index',idx.ravel().astype('i'));mesh.update()
    return add(bpy.data.objects.new('set',mesh))
def run(j):
    src=Path(j['cad']);slot=j.get('slot')
    with np.load(src,allow_pickle=False) as g:
        if slot is None:pieces=[scene_mesh(g,slice(None))]
        else:pieces=[scene_mesh(g,(g['owner']==slot)==a) for a in [False,True]]
    for view in j['views']:
        dest=Path(view['dest'])
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():continue
        pose=view['pose'];r=np.array(pose['R']);T=np.array(pose['T'])
        A=r@np.diag([1,-1,-1]);C=-r@T
        cam.matrix_world=mathutils.Matrix.Translation(C)@mathutils.Matrix(A.tolist()).to_4x4()
        cam.data.lens=18*pose['f']
        light.location=tuple(C+A@np.array(view.get('lamp',[-.7,1.2,.25])))
        light.rotation_euler=(-light.location).to_track_quat('-Z','Y').to_euler()
        light.data.energy=view.get('power',46)
        bg.inputs[0].default_value=(*view.get('bg',[.5,.44,.38]),1.)
        s.cycles.seed=view.get('seed',431)
        if slot is not None:
            pieces[-1].hide_render=view.get('hide',False)
            pieces[-1].matrix_world=mathutils.Matrix(view.get('transform',np.eye(4).tolist()))
        temp=dest.with_suffix('.part.png')
        s.render.filepath=str(temp)
        bpy.ops.render.render(write_still=True)
        temp.replace(dest)
    for ob in pieces:
        m=ob.data;bpy.data.objects.remove(ob,do_unlink=True);bpy.data.meshes.remove(m)
if s.render.engine!="CYCLES" or s.cycles.device!="GPU" or p.compute_device_type!="OPTIX":
    raise RuntimeError("Cycles GPU setup failed")
print("[R3 OPTIX OK]",pci,matched[0].id,flush=True)
if sys.argv[-1]!="--devices-only":
    for j in json.loads(Path(sys.argv[-1]).read_bytes()):
        run(j)
