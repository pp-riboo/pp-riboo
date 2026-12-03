"""Verify complete normal-CAD surface geometry without opening query labels."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from surface import load_ply, render


def main():
    root = Path(__file__).resolve().parent
    research = root.parent
    records = json.loads((research/'alignment_v22/source/development-records.json').read_text(encoding='utf-8'))
    row = next(r for r in records if r['split'] == 'train')
    path = (research/row['mesh']).resolve()
    if not path.is_relative_to(research.resolve()):
        raise ValueError('Mesh outside research directory')
    vertices, faces, colors = load_ply(path)
    center = (vertices.min(0)+vertices.max(0))/2
    diameter = np.linalg.norm(vertices.max(0)-vertices.min(0))
    vertices = (vertices-center)/diameter
    position = np.array([1.,1.,1.]); position *= 1.5/np.linalg.norm(position)
    forward = -position/np.linalg.norm(position)
    right = np.cross(forward, [0,1,0]); right /= np.linalg.norm(right)
    rotation = np.stack([right,np.cross(forward,right),forward],axis=1)
    intrinsic = np.array([[128,0,64],[0,128,64],[0,0,1.]])
    start = time.perf_counter()
    surface = render(vertices,faces,rotation,position,intrinsic,size=(128,128),colors=colors)
    seconds = time.perf_counter()-start
    if not surface.mask.any():
        raise AssertionError('Empty surface')
    camera = (surface.world[surface.mask]-position) @ rotation
    projected = camera @ intrinsic.T
    yy,xx = np.where(surface.mask)
    error = np.max(np.abs(projected[:,:2]/projected[:,2,None]-np.stack([xx,yy],axis=1)))
    assert error < 1e-7
    assert np.max(np.abs(camera[:,2]-surface.depth[surface.mask])) < 1e-7
    report = {'passed':True,'input_mesh':path.relative_to(research).as_posix(),
              'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
              'vertices':len(vertices),'triangles':len(faces),'vertex_truncation':False,
              'foreground_pixels':int(surface.mask.sum()),'world_reprojection_max_px':float(error),
              'cpu_seconds':seconds,'resolution':[128,128],
              'query_labels_read':False,'model_accuracy_measured':False,'active_models_changed':False}
    (root/'results').mkdir(exist_ok=True)
    (root/'results/public-mesh-smoke.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__ == '__main__': main()
