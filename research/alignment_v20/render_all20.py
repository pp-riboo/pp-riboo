"""Geometry templates only; external query pixels/GT are not read."""
from render20 import *
import argparse,time

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--split',choices=['development','external'],default='development');a=parser.parse_args();setup();selection=read(ROOT/'source/selection.json');records={};out=ROOT/f'source/templates-{a.split}.json';assert not out.exists()
 if a.split=='development':
  for seq,r in read(R/'alignment_v19/source/templates-development.json')['records'].items():records[seq]={**r,'templates':[{**t,'path':'../alignment_v19/'+t['path']} for t in r['templates']]}
 for seq,split in sorted(selection['sequences'].items()):
  if (split=='external')!=(a.split=='external'):continue
  path=ROOT/'public/mobilebrick'/seq/'mesh/gt_mesh.ply';size=next(r['size'] for r in selection['files'] if r['name']==seq+'/mesh/gt_mesh.ply');start=time.monotonic()
  while not path.exists() or path.stat().st_size!=size:
   assert time.monotonic()-start<10800;time.sleep(10)
  mesh=read_mesh(path);records[seq]={'split':split,'mesh_sha256':sha(path),'center':mesh['center'].tolist(),'diameter':mesh['diameter'],'templates':templates(mesh,ROOT/'renders'/seq)};print('Rendered',seq,flush=True)
 dump(out,{'records':records,'renderer_sha256':sha(ROOT/'render20.py'),'query_gt_used':False});print('Templates complete',a.split,len(records),flush=True)

if __name__=='__main__':main()
