from pipeline22 import *
def main():
 import argparse,render20
 parser=argparse.ArgumentParser();parser.add_argument('photo',type=Path);parser.add_argument('--mesh',type=Path,required=True);args=parser.parse_args();setup();lock=read(ROOT/'results/frozen.json');folder=ROOT/'cache/cli-templates'/sha(args.mesh);index=folder/'index.json'
 for n,h in lock['models'].items():assert sha(ROOT/'results'/n)==h
 if not index.exists():
  previous=render20.ROOT
  try:render20.ROOT=ROOT;records=render20.templates(render20.read_mesh(args.mesh),folder)
  finally:render20.ROOT=previous
  dump(index,records)
 refs=[{**t,'path':str(ROOT/t['path'])} for t in read(index)];p=Pipeline22();raw=p.predict(args.photo,'custom',args.mesh,refs);out=decide(raw,lock['policy']['threshold'],lock['policy']['min_frame']);out['proposals']=raw['proposals'];out['scope']='Research RGB plus supplied normal geometry; no missing-part verdict or automatic approval. Approximate training-set camera focal.';print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
