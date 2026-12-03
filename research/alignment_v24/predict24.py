from pipeline24 import *

def main():
 import argparse,render20
 parser=argparse.ArgumentParser();parser.add_argument('photo',type=Path);parser.add_argument('--mesh',type=Path,required=True);args=parser.parse_args();setup();lock=read(ROOT/'results/frozen.json')
 for n,h in lock['models'].items():assert sha(ROOT/'results'/n)==h
 for n in ['pipeline24.py','utils24.py','predict24.py']:assert sha(ROOT/n)==lock['sources'][n]
 for n,h in lock['dependencies'].items():assert sha(R/n)==h
 folder=ROOT/'cache/cli-templates'/sha(args.mesh);index=folder/'index.json'
 if not index.exists():
  previous=render20.ROOT
  try:render20.ROOT=ROOT;records=render20.templates(render20.read_mesh(args.mesh),folder)
  finally:render20.ROOT=previous
  dump(index,records)
 refs=[{**t,'path':str(ROOT/t['path'])} for t in read(index)];p=Pipeline24();raw=p.predict24(args.photo,'custom',args.mesh,refs);out=decide24(raw,lock['policy']);out['scope']='Research target foreground/pose only; known normal CAD required. Not missing-part or origami-error approval.';out['training_version']='v24-consolidation';out['app_applied']=False;print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
