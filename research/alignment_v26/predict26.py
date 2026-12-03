from pipeline26 import *

def main():
 import argparse,render20
 parser=argparse.ArgumentParser(description='Known normal CAD foreground/pose research; never assembly approval.')
 parser.add_argument('photo',type=Path);parser.add_argument('--mesh',type=Path,required=True);args=parser.parse_args();setup();lock=read(ROOT/'results/frozen.json')
 for n,h in lock['models'].items():assert sha(ROOT/'results'/n)==h
 for n,h in lock['artifacts'].items():assert sha(ROOT/'results'/n)==h
 for n,h in lock['sources'].items():assert sha(ROOT/n)==h
 for n,h in lock['dependencies'].items():assert sha(R/n)==h
 folder=ROOT/'cache/cli-templates'/sha(args.mesh);index=folder/'index.json'
 if not index.exists():
  previous=render20.ROOT
  try:render20.ROOT=ROOT;records=render20.templates(render20.read_mesh(args.mesh),folder)
  finally:render20.ROOT=previous
  dump(index,records)
 refs=[{**t,'path':str(ROOT/t['path'])} for t in read(index)];p=Pipeline26();raw=p.predict24(args.photo,'custom',args.mesh,refs);out=decide24(raw,lock['policy']);out.update(scope='Known normal CAD foreground/pose only; not missing-part or origami-error approval.',training_version='v26-surface-heads',app_applied=False,can_advance=False);print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
