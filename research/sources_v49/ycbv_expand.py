"""Small scene-separated YCB-V real training subset; never opens official test."""
from ycbv_sample import *
import ycbv_sample as remote
import numpy as np

def main():
 prior_accounting=json.loads((HERE/'transfer-accounting-check.json').read_text())
 remote.CAP=100_000_000-prior_accounting['known_archive_body_bytes']-2_000_000
 tree=json.loads((HERE/'ycbv-tree.json').read_text());sizes={r['path']:r['size'] for r in tree}
 data=RemoteZip.__new__(RemoteZip);data.volumes=[(p,sizes[p]) for p in ['ycbv_train_real.z01','ycbv_train_real.zip']]
 data.members=json.loads((HERE/'ycbv-train-catalog.json').read_text());data.index={r['name']:r for r in data.members}
 destination=HERE/'ycbv_scene_subset';destination.mkdir(exist_ok=True)
 prior_partial_transfer=2*(65557+7567)
 for cached in destination.glob('*/*'):
  if cached.is_file() and cached.suffix=='.json':
   entry=data.index['train_real/'+cached.relative_to(destination).as_posix()];prior_partial_transfer+=entry['compressed']+30
 for cached in destination.glob('*/rgb/*-source.png'):
  member='train_real/'+cached.relative_to(destination).as_posix().replace('-source.png','.png');prior_partial_transfer+=data.index[member]['compressed']+30
 for cached in destination.glob('*/mask_visib/*.png'):
  entry=data.index['train_real/'+cached.relative_to(destination).as_posix()];prior_partial_transfer+=entry['compressed']+30
 models=RemoteZip.__new__(RemoteZip);models.volumes=[('ycbv_models.zip',sizes['ycbv_models.zip'])]
 models.members=json.loads((HERE/'ycbv-model-catalog.json').read_text());models.index={r['name']:r for r in models.members}
 selected=[]
 for scene in range(4):
  folder=f'train_real/{scene:06d}'
  images=sorted(r['name'] for r in data.members if r['name'].startswith(folder+'/rgb/') and r['name'].endswith('.png'))
  assert len(images)>4
  for i in np.linspace(0,len(images)-1,4).round().astype(int):selected.append(dict(scene=f'{scene:06d}',frame=int(Path(images[i]).stem),member=images[i],role='train' if scene<3 else 'dev'))
 (HERE/'ycbv-selection.json').write_text(json.dumps(dict(rows=selected,official_split='train_real',test_used=False,selection_before_pixels=True,source_roles='Scenes000000-000002 train;000003 development; no test split'),indent=2),encoding='utf-8')
 scenes={};records=[];objects=set();all_files=[]
 def save(archive,member,path):
  target=destination/path
  blob=target.read_bytes() if target.exists() else None
  metadata=archive.index[member]
  cached=blob is not None and len(blob)==metadata['uncompressed'] and binascii.crc32(blob)&0xffffffff==metadata['crc']
  if not cached:
   blob=archive.read(member);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(blob)
  all_files.append(dict(path=path,member=member,bytes=len(blob),sha256=sha(blob),crc_valid=True));return blob
 for row in selected:
  scene=row['scene'];folder=f'train_real/{scene}';frame=row['frame']
  if scene not in scenes:
   scenes[scene]={key:json.loads(save(data,f'{folder}/{key}.json',f'{scene}/{key}.json')) for key in ['scene_gt','scene_gt_info','scene_camera']}
  actual=scenes[scene];gt=actual['scene_gt'][str(frame)];info=actual['scene_gt_info'][str(frame)];camera=actual['scene_camera'][str(frame)]
  assert len(gt)==len(info) and len(gt)>1 and len(camera['cam_K'])==9
  rgb=save(data,row['member'],f'{scene}/rgb/{frame:06d}-source.png')
  image=Image.open(io.BytesIO(rgb));image.load();target=destination/f'{scene}/rgb/{frame:06d}.png';image.convert('RGB').save(target)
  masks=[]
  for i,(g,gi) in enumerate(zip(gt,info)):
   member=f'{folder}/mask_visib/{frame:06d}_{i:06d}.png';local=f'{scene}/mask_visib/{frame:06d}_{i:06d}.png';blob=save(data,member,local)
   mask=np.array(Image.open(io.BytesIO(blob)).convert('L'))>0;assert mask.shape==(image.height,image.width)
   y,x=np.where(mask)
   # BOP stores max-min extents, not inclusive pixel counts (+1).
   bbox=[int(x.min()),int(y.min()),int(x.max()-x.min()),int(y.max()-y.min())] if len(x) else [-1,-1,-1,-1]
   assert bbox==gi['bbox_visib']
   # Upstream rounded/rendered GT counts occasionally differ by one pixel.
   pixel_delta=int(mask.sum())-gi['px_count_visib']
   assert abs(pixel_delta)<=max(5,0.001*gi['px_count_visib']),('mask_gt_disagreement',scene,frame,i,pixel_delta)
   assert len(g['cam_R_m2c'])==9 and len(g['cam_t_m2c'])==3 and g['cam_t_m2c'][2]>0
   objects.add(g['obj_id']);masks.append(dict(path=local,object_id=g['obj_id'],bbox=bbox,visible_pixels=int(mask.sum()),upstream_gt_visible_pixels=gi['px_count_visib'],source_pixel_count_delta=pixel_delta,pose_index=i))
  records.append(dict(row,image=target.relative_to(destination).as_posix(),image_sha256=sha(target.read_bytes()),resolution=list(image.size),masks=masks,exif_removed=True,license='MIT: official BOP dataset card and packaged notice',LEGO=False,training_used=False,evaluation_used=False))
  print('YCB-V verified train-source sample',scene,frame,'objects',len(gt),flush=True)
 for objid in sorted(objects):
  member=f'models/obj_{objid:06d}.ply';blob=save(models,member,f'models/obj_{objid:06d}.ply');assert blob.startswith(b'ply\n') or blob.startswith(b'ply\r\n')
  header=blob.split(b'end_header',1)[0].decode('ascii')
  for line in header.splitlines():
   if line.startswith('comment TextureFile '):
    # Source textures are ~10MB each. Geometry alone supports instance/pose
    # transfer. Retain already acquired textures; fetch no more under the cap.
    texture=line.split('comment TextureFile ',1)[1].strip();assert '/' not in texture and '\\' not in texture
    if (destination/'models'/texture).exists():save(models,'models/'+texture,'models/'+texture)
  geometry=destination/f'models_geometry/obj_{objid:06d}.ply';geometry.parent.mkdir(exist_ok=True)
  geometry.write_bytes(b'\n'.join(line for line in blob.split(b'\n') if not line.startswith(b'comment TextureFile ')))
 save(models,'models/models_info.json','models/models_info.json')
 report=dict(rows=records,files=all_files,official_split='train_real',public_source='https://huggingface.co/datasets/bop-benchmark/ycbv',license='MIT',images=len(records),source_scenes=4,train_images=12,dev_images=4,test_images=0,objects=sorted(objects),new_transfer_bytes=remote.used,prior_archive_transfer_bytes=prior_accounting['known_archive_body_bytes'],cumulative_sample_transfer_bytes=remote.used+prior_accounting['known_archive_body_bytes'],metadata_transfer_allowance_bytes=2_000_000,source_images_and_masks_crc_valid=True,no_scene_role_overlap=True,no_personal_submission=True,external_upload=False,training_used=False,evaluation_used=False,LEGO=False,textured_CAD_complete=False,standalone_geometry_complete=True,geometry_derived_change='Removed only optional TextureFile comment; vertices/faces/coordinates unchanged')
 assert report['cumulative_sample_transfer_bytes']+2_000_000<100_000_000
 (HERE/'ycbv-subset.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 (HERE/'transfer-accounting-check.json').write_text(json.dumps(dict(known_archive_body_bytes=report['cumulative_sample_transfer_bytes'],metadata_allowance_bytes=2_000_000,limit_bytes=100_000_000),indent=2),encoding='utf-8')
 print('YCBV SUBSET READY',report['images'],report['objects'],report['cumulative_sample_transfer_bytes'],flush=True)

if __name__=='__main__':main()
