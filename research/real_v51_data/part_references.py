"""Make 72 canonical references per known part, matching PIXIE camera/raster settings."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from PIL import Image
from cad_sources import HERE, PROJECT, IDS
from omr_import import Importer
sys.path.insert(0, str(PROJECT/'research/alignment_v20'))
import render20

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

class Resolved(Importer):
    def lines(self, name):
        if name in self.sections:
            return self.sections[name]
        verified = self.sources[name]
        path=PROJECT/verified['path']
        assert sha(path)==verified['sha256']
        return path.read_text(encoding='utf-8-sig').splitlines()

def surfaces(part, sources):
    main = sources[part+'.dat']
    assert sha(PROJECT/main['path'])==main['sha256']
    loader=Resolved(PROJECT/main['path'], HERE/'ldraw')
    loader.sources=sources
    data=loader.convert(part)['parts'][0]
    points=np.asarray(data['vertices']).reshape(-1,3)
    # Importer outputs both windings for rendering. Keep one triangle of each pair.
    faces=np.asarray(data['triangles']).reshape(-1,3)[::2]
    triangles=points[faces]
    a=triangles[:,1]-triangles[:,0]
    b=triangles[:,2]-triangles[:,0]
    cross=np.cross(a,b)
    weights=np.linalg.norm(cross,axis=1)
    normals=cross/np.maximum(weights[:,None],1.e-12)
    rng=np.random.default_rng(int(part))
    indices=rng.choice(len(faces),size=90_000,p=weights/weights.sum())
    uv=rng.uniform(size=(len(indices),2))
    uv[uv.sum(1)>1] = 1-uv[uv.sum(1)>1]
    samples=triangles[indices,0]+uv[:,0:1]*a[indices]+uv[:,1:2]*b[indices]
    center=(points.max(0)+points.min(0))*.5
    diameter=np.linalg.norm(points.max(0)-points.min(0))
    return (samples-center)/diameter,normals[indices]

def main():
    if (HERE/'part-references.json').is_file():
        raise SystemExit('References already frozen')
    manifest=json.loads((HERE/'cad-sources.json').read_text())['files']
    rows=[]
    K=np.array([[260.,0.,128.],[0.,260.,128.],[0.,0.,1.]])
    for part in IDS:
        folder=HERE/'part-references'/part
        folder.mkdir(exist_ok=True,parents=True)
        points,normals=surfaces(part,manifest)
        for i,(elevation,azimuth) in enumerate((e,a) for e in (-75,-45,-15,15,45,75) for a in range(0,360,30)):
            e,a=np.radians([elevation,azimuth])
            direction=np.array([np.cos(e)*np.cos(a),np.sin(e),np.cos(e)*np.sin(a)])
            image,mask=render20.raster(points,normals,render20.camera(direction),direction*1.5,K)
            crop,info=render20.object_crop(image,mask/255,256)
            assert info['found']
            fg=crop.min(2)<225
            assert not (fg[0].any() or fg[-1].any() or fg[:,0].any() or fg[:,-1].any()), (part,i)
            area=fg.mean()
            assert .01 < area < .8, (part,i,area)
            path=folder/f'{i:03}.png'
            Image.fromarray(crop).save(path)
            rows.append(dict(part=part,view=i,elevation=elevation,azimuth=azimuth,
                             fraction=float(area),path=path.relative_to(HERE).as_posix(),sha256=sha(path)))
        print('rendered',part,'72',flush=True)
    (HERE/'part-references.json').write_text(json.dumps(dict(
        files=rows,cad_sources_sha256=sha(HERE/'cad-sources.json'),num_angles=72,
        canonical_renderer_sha256=sha(PROJECT/'research/alignment_v20/render20.py'),
        method='Area-weighted deterministic samples on actual uncolored LDraw CAD surface. Same camera, raster, crop and view grid as PIXIE baselines. Four runtime rolls. No photo or pose inputs.'
    ),indent=2),encoding='utf-8')

if __name__=='__main__':
    main()
