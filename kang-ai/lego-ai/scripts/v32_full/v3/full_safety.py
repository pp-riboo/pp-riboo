"""GPU isolation and exact instance-level error transformations."""
import re
import numpy as np
try:
    from .render_common import require, logical_matrix
except ImportError:
    from render_common import require, logical_matrix


def transform_delta(original, modified):
    old=logical_matrix(original); new=logical_matrix(modified)
    require(np.isfinite(old).all() and np.isfinite(new).all(), 'Nonfinite transform')
    delta=new@np.linalg.inv(old)
    r=delta[:3,:3]
    # MPD matrices can contain rounded rotations. Preserve the actual provided transform.
    require(np.allclose(r.T@r,np.eye(3),atol=.003) and abs(np.linalg.det(r)-1)<.003, 'Error is not a rigid pose change')
    require(np.allclose(delta@old,new,atol=1e-10), 'Transform delta mismatch')
    return delta


def configure_optix(bpy, pci, check_only=False):
    require(re.fullmatch(r'[0-9a-f]{2}:[0-9a-f]{2}',pci) is not None,'Invalid permitted PCI address')
    prefs=bpy.context.preferences.addons['cycles'].preferences
    if not check_only:
        prefs.compute_device_type='OPTIX'
        prefs.refresh_devices()
    require(prefs.compute_device_type=='OPTIX','OptiX unavailable')
    devices=list(prefs.devices)
    gpu=[d for d in devices if d.type!='CPU']
    require(gpu and all(re.search(r':'+re.escape(pci)+r'(?:_|$)',d.id.lower()) for d in gpu),'Unexpected visible GPU: '+str([(d.name,d.type,d.id) for d in gpu]))
    allowed=[d for d in gpu if d.type=='OPTIX']
    require(len(allowed)==1,'Expected exactly one authorized OptiX device')
    for d in devices:
        if not check_only: d.use=(d.id==allowed[0].id)
        require(bool(d.use)==(d.id==allowed[0].id),'Unexpected enabled render device: '+str(d.id))
    scene=bpy.context.scene
    if not check_only:
        scene.render.engine='CYCLES';scene.cycles.device='GPU'
    require(scene.render.engine=='CYCLES' and scene.cycles.device=='GPU','GPU render engine changed')
    print('[GPU CHECK PASS]',allowed[0].id,flush=True)
    return allowed[0].id


def configure_metal(bpy, device_id, check_only=False):
    prefs=bpy.context.preferences.addons['cycles'].preferences
    if not check_only:
        prefs.compute_device_type='METAL';prefs.refresh_devices()
    require(prefs.compute_device_type=='METAL','Metal unavailable')
    devices=list(prefs.devices);allowed=[d for d in devices if d.type=='METAL']
    require(len(allowed)==1 and allowed[0].id==device_id,'Unexpected Metal device')
    for d in devices:
        if not check_only:d.use=(d.type=='METAL' and d.id==device_id)
        require(bool(d.use)==(d.type=='METAL' and d.id==device_id),'Unexpected enabled render device: '+str(d.id))
    scene=bpy.context.scene
    if not check_only:scene.render.engine='CYCLES';scene.cycles.device='GPU'
    require(scene.render.engine=='CYCLES' and scene.cycles.device=='GPU','GPU render engine changed')
    print('[GPU CHECK PASS]',device_id,flush=True)
    return device_id


def apply_error_transform(bpy, objects, parts, label, Matrix):
    by={p['instance_id']:p for p in parts}; uid=label['instance_id']; p=by[uid]; kind=label['error_type']
    require(kind in ('missing','wrong_position','wrong_rotation') and label['training_eligible'] and label['validation_status']=='candidate_passed','Ineligible error')
    require(label['original_transform']=={'position':p['position'],'matrix':p['matrix']} and label['part_id']==p['part_id'] and str(label['color'])==str(p['color']),'Label/normal mismatch')
    require({str(o['instance_id']) for o in objects}==set(by),'Normal model identity mismatch')
    for o in objects:
        q=by[str(o['instance_id'])]
        require(o.parent is None and str(o['part_id'])==q['part_id'] and str(o['color'])==str(q['color']) and np.allclose(o['ldraw_position'],q['position'],atol=1e-5) and np.allclose(o['ldraw_matrix'],np.asarray(q['matrix']).ravel(),atol=1e-5),'Normal object metadata mismatch: '+o.name)
    target=[o for o in objects if str(o['instance_id'])==uid];rest=[o for o in objects if str(o['instance_id'])!=uid]
    require(target and (kind!='missing' or rest),'Cannot remove an empty assembly')
    if kind=='missing':
        require(label['modified_transform'] is None,'Invalid missing transform')
        for o in target: bpy.data.objects.remove(o,do_unlink=True)
        return rest
    modified={**p,**label['modified_transform']};delta=transform_delta(p,modified)
    changed=[]
    for o in target:
        want=delta@np.asarray(o.matrix_world)
        o.matrix_world=Matrix(want.tolist())
        o['ldraw_position']=modified['position'];o['ldraw_matrix']=np.asarray(modified['matrix']).ravel().tolist()
        o['is_error']=True;o['error_type']=kind
        changed.append((o,want))
    bpy.context.view_layer.update()
    for o,want in changed:require(np.allclose(np.asarray(o.matrix_world),want,atol=2e-7,rtol=1e-5),'Actual component transform mismatch: '+o.name)
    print('[ERROR TRANSFORM PASS]',kind,uid,len(target),flush=True)
    return objects
