"""CLI for the frozen recovery module; all v26 weights and policy remain fixed."""
from recovery_r1 import *

def main():
 import argparse,render20
 parser=argparse.ArgumentParser(description='Normal CAD pose with proposal-zero recovery; no assembly approval.');parser.add_argument('photo',type=Path);parser.add_argument('--mesh',type=Path,required=True);args=parser.parse_args();setup();lock=read(ROOT/'results/frozen.json');parent=read(V26/'results/frozen.json');assert sha(V26/'results/frozen.json')==lock['parent_frozen_sha256'];assert lock['policy']==parent['policy']
 for n,h in lock['sources'].items():assert sha(ROOT/n)==h
 for key,base in [('models',V26/'results'),('sources',V26),('artifacts',V26/'results'),('dependencies',R)]:
  for n,h in parent[key].items():assert sha(base/n)==h
 base=V26 if (V26/'cache/cli-templates'/sha(args.mesh)/'index.json').exists() else ROOT;folder=base/'cache/cli-templates'/sha(args.mesh);index=folder/'index.json'
 if not index.exists():
  previous=render20.ROOT
  try:render20.ROOT=base;records=render20.templates(render20.read_mesh(args.mesh),folder)
  finally:render20.ROOT=previous
  dump(index,records)
 records=read(index)
 for t in records:assert sha(base/t['path'])==t['sha256']
 refs=[{**t,'path':str(base/t['path'])} for t in records];p=Recovery();raw=p.predict(args.photo,'custom',args.mesh,refs);out=decide24(raw,lock['policy']);out.update(scope='Normal CAD foreground/pose only, not missing-part or origami approval.',training_version='v26-weights-with-r1-candidate-recovery',recovery=raw['recovery'],app_applied=False,can_advance=False);print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
