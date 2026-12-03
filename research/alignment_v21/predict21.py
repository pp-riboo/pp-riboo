"""Local research CLI; no upload, no automatic assembly approval."""
from pipeline21 import *
from metrics21 import policy
def main():
 import argparse,render20
 parser=argparse.ArgumentParser();parser.add_argument('photo',type=Path);parser.add_argument('--mesh',type=Path,required=True);args=parser.parse_args();setup();lock=read(ROOT/'results/frozen.json');assert sha(ROOT/'results/local.pt')==lock['checkpoint_sha256'];folder=ROOT/'cache/cli-templates'/sha(args.mesh);index=folder/'index.json'
 if not index.exists():
  mesh=render20.read_mesh(args.mesh);previous=render20.ROOT
  try:render20.ROOT=ROOT;records=render20.templates(mesh,folder)
  finally:render20.ROOT=previous
  dump(index,records)
 refs=[{**t,'path':str(ROOT/t['path'])} for t in read(index)];p=Pipeline21();out=p.predict(args.photo,'custom',args.mesh,refs);out=policy(out,refs,lock['policy']['score_floor'],lock['policy']['max_deviation_deg']);out.pop('candidates',None);out['scope']='Research approximate RGB/known-mesh alignment, not a missing-part verdict. Camera focal estimated from training set.';print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
