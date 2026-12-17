"""Read-only normal BLEND RGB preview at a selected canonical camera."""
import bpy
import sys,json
from pathlib import Path
from mathutils import Matrix,Vector
import numpy as np


def main():
    j=json.loads(Path(sys.argv[sys.argv.index('--')+1]).read_text());cam=j['camera'];out=Path(j['output']);s=bpy.context.scene
    if bpy.app.version[:3]!=(4,2,1):raise RuntimeError('Blender 4.2.1 required')
    meshes=[o for o in s.objects if o.type=='MESH' and len(o.data.vertices)]
    ids={str(o.get('instance_id','')) for o in meshes}
    if ids!=set(j['instance_ids']):raise RuntimeError('Unexpected logical instance set')
    # Review only: original colors/materials, neutral lighting, no floor or random environment.
    for o in list(s.objects):
        if o.type in ('CAMERA','LIGHT'):bpy.data.objects.remove(o,do_unlink=True)
    c=bpy.data.cameras.new('V32ReviewCamera');obj=bpy.data.objects.new('V32ReviewCamera',c);s.collection.objects.link(obj);s.camera=obj
    obj.matrix_world=Matrix(cam['camera_to_world_blender']);c.type='PERSP';c.sensor_fit='HORIZONTAL';c.sensor_width=36.;c.lens=36.*cam['intrinsic_matrix'][0][0]/512.;c.shift_x=0;c.shift_y=0;c.clip_start=.0001;c.clip_end=100
    if not np.allclose(np.asarray(obj.matrix_world),cam['camera_to_world_blender'],atol=1e-6):raise RuntimeError('Camera matrix mismatch')
    center=Vector(cam['target']);r=max(float(cam['distance']),.02)
    w=bpy.data.worlds.new('V32ReviewWorld');w.use_nodes=True;w.node_tree.nodes.get('Background').inputs['Color'].default_value=(.6,.6,.6,1);w.node_tree.nodes.get('Background').inputs['Strength'].default_value=.55;s.world=w
    for i,(offset,power) in enumerate([((1,-1,2),35),((-1,1,1),22),((0,1,2),16)]):
        light=bpy.data.lights.new('V32ReviewLight'+str(i),'AREA');o=bpy.data.objects.new(light.name,light);s.collection.objects.link(o);o.location=center+Vector(offset)*r;o.rotation_euler=(center-o.location).to_track_quat('-Z','Y').to_euler();light.energy=power*r*r;light.shape='DISK';light.size=r*1.6
    s.render.engine='CYCLES';s.cycles.device='CPU';s.cycles.samples=16;s.cycles.use_denoising=True;s.render.resolution_x=512;s.render.resolution_y=512;s.render.resolution_percentage=100;s.render.pixel_aspect_x=1;s.render.pixel_aspect_y=1;s.render.use_border=False;s.render.use_crop_to_border=False;s.render.use_compositing=False;s.render.use_sequencer=False;s.render.film_transparent=True;s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGBA';s.render.image_settings.color_depth='8';s.render.filepath=str(out);s.view_settings.view_transform='AgX';s.view_settings.exposure=0;s.view_settings.gamma=1
    bpy.context.view_layer.update();bpy.ops.render.render(write_still=True)
    if not out.is_file():raise RuntimeError('Missing RGB preview')
    print('[REVIEW RGB PASS]',out,flush=True)

if __name__=='__main__':main()
