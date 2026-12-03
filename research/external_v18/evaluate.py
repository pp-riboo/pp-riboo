"""One locked external-source evaluation; no threshold search on test labels."""
from train import *
from baseline import predict_baseline

def summarize(records):
 if not records:return {'count':0}
 y=torch.tensor([r['label'] for r in records]);s=torch.tensor([r['score'] for r in records],dtype=torch.double);p=torch.tensor([r['prediction'] for r in records]);m=met(y,p.double(),.5);m.pop('threshold');pos=s[y==1];neg=s[y==0];auc=float(((pos[:,None]>neg).double()+.5*(pos[:,None]==neg).double()).mean()) if len(pos) and len(neg) else None
 return {**m,'count':len(records),'auc':auc,'alignment_accepted':sum(r['registration_success'] for r in records)}

def main():
 setup();out=ROOT/'results';assert not(out/'external-evaluation-start.json').exists(),'External evaluation already consumed: preserve it, no retuning.';selection=read(out/'selection-before-external.json');baseline=read(out/'baseline-lock.json');rows=read(ROOT/'records.json');ids=[i for i,r in enumerate(rows) if r['split']=='external' and r['role']=='query'];assert len(ids)==240 and all(rows[i]['domain']=='PIXIE-real' for i in ids)
 for b in selection['members']:assert sha(out/b['checkpoint'])==b['sha256']
 dump(out/'external-evaluation-start.json',{'selection_sha256':sha(out/'selection-before-external.json'),'baseline_lock_sha256':sha(out/'baseline-lock.json'),'protocol_sha256':sha(ROOT/'protocol.json'),'amendment_sha256':sha(ROOT/'protocol-amendment.json'),'records_sha256':sha(ROOT/'records.json'),'evaluation_source_sha256':sha(Path(__file__)),'models_frozen_before_test_scoring':True,'image_ids':ids,'threshold_search_on_test':False});(out/'evaluation-source-at-start.py').write_bytes(Path(__file__).read_bytes())
 reg={f:read(out/f'{f}-registration.json') for f in ['v15','v16']};allpred={};allmetrics={};pair=torch.load(ROOT/'cache/pairs.pt',weights_only=True)['pairs'][ids];v18logits=[]
 def save(name,score,threshold,family):
  pred=[{'path':rows[i]['path'],'work':rows[i]['work'],'scenario':rows[i]['scenario'],'label':rows[i]['label'],'score':float(v),'threshold':float(threshold),'prediction':int(float(v)>=threshold),'registration_success':bool(reg[family][i]['success']),'can_advance':False} for i,v in zip(ids,score)];allpred[name]=pred;allmetrics[name]={'all':summarize(pred),'by_work':{w:summarize([p for p in pred if p['work']==w]) for w in sorted({p['work'] for p in pred})},'by_scenario_type':{s:summarize([p for p in pred if ('assembly_mistake_with_clutter' if p['scenario'].startswith('assembly_mistake_with_clutter') else 'assembly_mistake' if p['scenario'].startswith('assembly_mistake') else 'clutter' if p['scenario'].startswith('clutter') else 'color')==s]) for s in ['assembly_mistake','assembly_mistake_with_clutter','clutter','color']},'alignment_accepted_subset':summarize([p for p in pred if p['registration_success']]),'threshold':threshold};print(name,allmetrics[name]['all'],flush=True)
 for name in ['v15','v17']:
  s=predict_baseline(name,ids,rows);save(name,[s[i] for i in ids],baseline[name]['threshold'],baseline[name]['family'])
 for b in selection['members']:
  m=PairClassifier().cuda();m.load_state_dict(torch.load(out/b['checkpoint'],weights_only=True,map_location='cpu')['state']);z=infer(m,pair);v18logits.append(z);save('v18-seed-'+str(b['seed']),z.sigmoid(),b['dev_metrics']['threshold'],'v15');del m;torch.cuda.empty_cache()
 save('v18',torch.stack(v18logits).mean(0).sigmoid(),selection['ensemble_dev']['threshold'],'v15');dump(out/'external-predictions.json',allpred);dump(out/'external-metrics.json',allmetrics);print('External evaluation complete. Frozen results; no post-test tuning.',flush=True)
if __name__=='__main__':main()
