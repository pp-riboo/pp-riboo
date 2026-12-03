from pipeline21 import *
from metrics21 import policy
from blind_guard21 import install
def main():
 import atexit
 setup();lock=read(ROOT/'results/frozen.json');assert not(ROOT/'results/test-start.json').exists()
 for n,h in lock['sources'].items():assert sha(ROOT/n)==h
 assert sha(ROOT/'results/local.pt')==lock['checkpoint_sha256'];dump(ROOT/'results/test-start.json',{'lock_sha256':sha(ROOT/'results/frozen.json'),'no_test_retuning':True});guard=install();atexit.register(lambda:dump(ROOT/'results/blind-guard.json',guard));baseline=read(OLD/'results/external-predictions.json')['v20'];manifest=read(OLD/'source/templates-external.json')['records'];legacy=read(R/'alignment_v19/source/templates-external.json')['records'];manifest.update({s:{**r,'templates':[{**t,'path':'../alignment_v19/'+t['path']} for t in r['templates']]} for s,r in legacy.items()});p=Pipeline21();out=[];settings=lock['policy']
 for i,r in enumerate(baseline):
  refs=[{**t,'path':str((OLD/t['path']).resolve())} for t in manifest[r['sequence']]['templates']];photo=OLD/r['path'];assert sha(photo)==r['sha256'];pred=p.predict(photo,r['sequence'],photo.parent.parent/'mesh/gt_mesh.ply',refs);pred=policy(pred,refs,settings['score_floor'],settings['max_deviation_deg']);out.append({**pred,'path':r['path'],'sequence':r['sequence'],'benchmark':r['benchmark'],'sha256':sha(photo)})
  if i%20==0:print('Blind v21',i,'/',len(baseline),flush=True)
 dump(ROOT/'results/test-predictions.json',out);dump(ROOT/'results/test-complete.json',{'predictions_sha256':sha(ROOT/'results/test-predictions.json'),'frozen_sha256':sha(ROOT/'results/frozen.json'),'count':len(out),'query_gt_used':False});print('Blind predictions committed',len(out),flush=True)
if __name__=='__main__':main()
