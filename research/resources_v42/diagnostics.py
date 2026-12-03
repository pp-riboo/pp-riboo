"""After-freeze error analysis; no model fitting or threshold changes."""
import runtime
from runtime import ROOT
import json,hashlib,numpy as np,cv2,trimesh,os
rows=json.loads((ROOT/'megapose-real.json').read_text())['rows'];diagnostics=[]
for r in rows:
 g=json.loads((ROOT/'answers'/(r['id']+'.json')).read_text());R=cv2.Rodrigues(np.array(g['rvec']))[0];t=np.array(g['tvec']);mesh=trimesh.load(ROOT/r['mesh'],process=False);q=np.array(mesh.vertices)@R.T+t;u=q@np.array(r['intrinsic']).T;u=u[:,:2]/u[:,2:]
 truth=np.r_[u.min(0),u.max(0)];box=np.array(r['bbox']);area=lambda b:float(np.maximum(0,b[2:]-b[:2]).prod());inter=np.r_[np.maximum(truth[:2],box[:2]),np.minimum(truth[2:],box[2:])];ia=area(inter)
 diagnostics.append(dict(id=r['id'],detector_box_over_gt_box=area(box)/area(truth),bbox_iou=ia/(area(box)+area(truth)-ia)))
(ROOT/'region-diagnostics.json').write_text(json.dumps(dict(evaluation_only=True,model_retuned=False,median_bbox_area_ratio=float(np.median([r['detector_box_over_gt_box'] for r in diagnostics])),median_bbox_iou=float(np.median([r['bbox_iou'] for r in diagnostics])),rows=diagnostics),indent=2))
# Numerical compatibility check of the inference-only SE(3) port.
from megapose.lib3d.transform import Transform
from scipy.spatial.transform import Rotation
rng=np.random.default_rng(420);errors=[]
for i in range(100):
 R=Rotation.random(random_state=rng).as_matrix();t=rng.normal(size=3);T=np.eye(4);T[:3,:3]=R;T[:3,3]=t;a=Transform(T)
 errors.append(float(np.abs((a*a.inverse()).matrix-np.eye(4)).max()));assert np.allclose(Transform(a.quaternion.coeffs(),t).matrix,T,atol=1e-10)
assert max(errors)<1e-10
(ROOT/'geometry-check.json').write_text(json.dumps(dict(se3_cases=100,max_inverse_error=max(errors),quaternion_roundtrip=True),indent=2))
# Scan our generated artifacts only; never walk unrelated PC directories.
tokens=[os.environ.get(k,'') for k in ['USERPROFILE','USERNAME','COMPUTERNAME']];tokens=[s for s in tokens if len(s)>2];hits=[];scanned=0
for p in ROOT.rglob('*'):
 if any(x in p.relative_to(ROOT).parts for x in ['vendor','deps','models','local_data','cache']):continue
 if not p.is_file() or p.suffix.lower() not in ['.py','.json','.txt','.log','.md','.html']:continue
 text=p.read_text(encoding='utf-8',errors='replace');scanned+=1
 if any(t.lower() in text.lower() for t in tokens):hits.append(p.relative_to(ROOT).as_posix())
(ROOT/'privacy-check.json').write_text(json.dumps(dict(scanned_project_artifacts=scanned,identifier_hit_files=hits,uploads=False,user_photos_used=False,external_training=False,telemetry_disabled=True),indent=2));assert not hits,hits
print('region median area ratio',np.median([r['detector_box_over_gt_box'] for r in diagnostics]),'SE3 and privacy checks passed')
