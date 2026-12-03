"""Product-independent, registered LDraw geometry export with identity binding."""
import hashlib,json,re
from pathlib import Path
import numpy as np
PROJECT=Path(__file__).resolve().parents[2]
ASSETS=PROJECT/'unity/Assets/Yaneodo/Resources/Lego'
def asset(key):
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}',key):raise ValueError('Invalid model key')
    path=ASSETS/(key+'.json')
    if not path.is_file():raise ValueError('Model is not registered')
    d=json.loads(path.read_text(encoding='utf-8'))
    if d.get('model_key')!=key or d.get('units')!='metres' or not d.get('instruction_mapping_reviewed'):raise ValueError('Model mapping is not reviewed')
    return d,hashlib.sha256(path.read_bytes()).hexdigest()
def export(key,folder):
    d,digest=asset(key);folder=Path(folder)/digest;folder.mkdir(parents=True,exist_ok=True);target=folder/'model.ply'
    if target.exists():return target,digest
    vertices=[];colors=[];faces=[];offset=0
    for p in d['parts']:
        v=np.array(p['vertices'],dtype='<f4').reshape(-1,3);f=np.array(p['triangles'],dtype='<u4').reshape(-1,3)
        # Importer emits each triangle followed by its reverse for double-sided Unity rendering.
        if len(f)%2 or not np.array_equal(f[1::2],f[::2][:,::-1]):raise ValueError('Unexpected triangle pairing')
        vertices.append(v);faces.append(f[::2]+offset);colors.append(np.tile(np.clip(np.array(p['base_color'])*255,0,255).astype('uint8'),(len(v),1)));offset+=len(v)
    v=np.concatenate(vertices);c=np.concatenate(colors);f=np.concatenate(faces)
    a=np.empty(len(v),dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')])
    for i,k in enumerate(['x','y','z']):a[k]=v[:,i]
    for i,k in enumerate(['red','green','blue']):a[k]=c[:,i]
    ff=np.empty(len(f),dtype=[('count','u1'),('ids','<u4',(3,))]);ff['count']=3;ff['ids']=f
    header=f'ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face {len(f)}\nproperty list uchar uint vertex_indices\nend_header\n'
    with target.open('wb') as stream:stream.write(header.encode());stream.write(a.tobytes());stream.write(ff.tobytes())
    return target,digest
