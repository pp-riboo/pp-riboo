"""Read-only audit of prior project-owned research; no global PC enumeration."""
from utils24 import *
import os,re,ast

def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(8*1024*1024):h.update(b)
 return h.hexdigest()

ACTIVE=['alignment_v20/results/detector.pt','alignment_v20/results/view.pt','alignment_v21/results/local.pt','alignment_v22/results/ranker.pt','alignment_v22/results/verifier.pt','alignment_v23/results/region.pt','alignment_v23/results/pose.pt']
ANCESTORS=['reference_v14/results/segmentation.pt','calibration_v15/results/segmentation.pt','alignment_v19/results/detector.pt']
PARENTS={ACTIVE[0]:'alignment_v19/results/detector.pt',ANCESTORS[2]:ANCESTORS[1],ANCESTORS[1]:ANCESTORS[0],ANCESTORS[0]:'lego_mad_v2/weights/resnet18-f37072fd.pth',ACTIVE[1]:'lego_mad_v2/weights/resnet18-f37072fd.pth',ACTIVE[2]:'lego_mad_v2/weights/resnet18-f37072fd.pth',ACTIVE[3]:ACTIVE[1],ACTIVE[4]:ACTIVE[2],ACTIVE[5]:'new random quality head',ACTIVE[6]:'new random quality head'}
PHOTO_ADAPTERS={'assembly_errors','assembly_errors_v2','assembly_errors_v3','lego_mad','lego_mad_v2','lego_mad_v3'}
AUX_ADAPTERS={'origamitrace','video_errors','video_errors_v2'}
KINDS={
 'assembly_errors':'IndustReal 사진 오류·고정 특징/분류층','assembly_errors_v2':'IndustReal 사진 오류·재학습 분류층','assembly_errors_v3':'IndustReal 사진 오류·정상 자료 보강',
 'lego_mad':'MAD 정상 특징 메모리','lego_mad_v2':'MAD 정상 특징 메모리 확장','lego_mad_v3':'MAD 정상 특징 메모리·대응 수정',
 'purelandfold':'정상 접기 자료','results':'정상 접기 진행도 기준 모델','origamitrace':'정상 접기 진행도','origami_errors':'오류 자료 조사·주석 확보; 오접기 모델 없음',
 'video_errors':'EgoOops 영상 오류 분류','video_errors_v2':'EgoOops 영상 오류 분류 보강','domain_expansion':'종이접기 형태 분류·MAD 정상 메모리',
 'vision_finetune':'종이접기 형태·레고 특징 CNN 미세조정','vision_improvement_v2':'종이접기 형태·레고 참조 비교 CNN 교차학습',
 'target_errors_v3':'레고 누락 집중 교차학습','pretraining_v4':'레고 참조 마스크·종이접기 자기지도','recovery_v5':'레고 위치 판정층·종이접기 특징 복구',
 'pose_v6':'정상 사진 2D 정렬·오류 위치','image_v7':'사진 전체 누락 판단층','recall_v8':'누락 순위·정상 보정','visibility_v9':'가림·대응 CNN 미세조정',
 'generalization_v10':'DINOv2 마지막 블록·레고 오류/종이접기 진행도','correspondence_v11':'국소 대응·합성 오류','preservation_v12':'누락 보존·대응 수정',
 'stability_v13':'초기값 안정화·앙상블','reference_v14':'오경보·영역 분할','calibration_v15':'누락·영역 분할 보강','robust_v16':'다중 크기·강건성 보강','calibration_v17':'작품별 보정·교차 적합',
 'external_v18':'LAD 실사진 미세조정·PIXIE 외부 평가','alignment_v19':'실사진 영역·CAD 시점','alignment_v20':'배경·상하 시점','alignment_v21':'국소 대응·PnP 정렬','alignment_v22':'목표 영역 비교·전체 형상 검증','alignment_v23':'실제 영역 후보·정렬 판단층','ldraw':'LDraw 3D 자산; 학습 모델 아님','improvement_round':'이전 학습 비교·조사'}

def main():
 inventories=[];artifacts=[];acquisitions=[];evidence=[]
 skip={'.deps','vendor','__pycache__','cache','previews','renders','weights','public'}
 for d in sorted(R.iterdir()):
  if not d.is_dir() or d.name.startswith('.') or d.name in ['__pycache__','torch-cache','alignment_v24']:continue
  counts={'images':0,'videos':0,'archives':0,'bytes':0};derived=0;own_models=[]
  for parent,dirs,files in os.walk(d):
   rel=Path(parent).relative_to(d);dirs[:]=[x for x in dirs if x not in ['.deps','vendor','__pycache__','cache','previews','renders','.git']]
   for name in files:
    p=Path(parent)/name;ext=p.suffix.lower()
    if ext in ['.jpg','.jpeg','.png','.webp','.bmp'] and 'weights' not in rel.parts:counts['images']+=1;counts['bytes']+=p.stat().st_size
    if ext in ['.mp4','.mov','.avi','.webm']:counts['videos']+=1;counts['bytes']+=p.stat().st_size
    if ext in ['.zip','.tar','.gz','.tgz']:counts['archives']+=1
    if ext in ['.pt','.pth','.npz','.pkl','.joblib'] and not any(x in rel.parts for x in ['weights','public','real','extracted','frames']) and not any(x in name.lower() for x in ['features','evaluation','predictions','targets','normalization']):
     key=p.relative_to(R).as_posix();record={'path':key,'bytes':p.stat().st_size,'sha256':digest(p),'kind':'trained_weight_or_memory_artifact','v23_use':'direct' if key in ACTIVE else 'ancestor_warm_start' if key in ANCESTORS else 'not_loaded_in_v23'};artifacts.append(record);own_models.append(key)
  metas=[]
  for folder in [d,d/'results',d/'results/lego',d/'results/origami']:
   if folder.exists():metas += [p.relative_to(R).as_posix() for p in folder.glob('*.json') if any(s in p.name for s in ['verification','manifest','selection','training','started','history','metrics','summary','folds','comparison'])]
  for p in d.glob('*.py'):
   if p.name.startswith(('train','run','model','network','pipeline','predict')) or p.name=='view_model.py':
    for n,line in enumerate(p.read_text(encoding='utf-8-sig').splitlines(),1):
     if any(s in line for s in ['load_state_dict','torch.load','np.load','pretrained=True']):evidence.append({'path':p.relative_to(R).as_posix(),'line':n,'code':line.strip()})
  state='direct components' if any(x.startswith(d.name+'/') for x in ACTIVE) else 'partial warm-start ancestry' if any(x.startswith(d.name+'/') for x in ANCESTORS) else 'separate retained task/model'
  app='research photo API adapter; not guide approval' if d.name in PHOTO_ADAPTERS else 'auxiliary API adapter; not photo UI/guide approval' if d.name in AUX_ADAPTERS else 'not registered in current server adapters'
  inventories.append({'family':d.name,'task':KINDS.get(d.name,'retained research resources'),'media_files_current':counts,'model_or_memory_artifacts':len(own_models),'artifacts':own_models,'training_evidence_files':metas,'training_status':'artifact and recorded result exist' if own_models and metas else 'resources/analysis only or inspect evidence','v23_relationship':state,'application_status':app})
  for p in list(d.glob('*acquisition*.json'))+list((d/'source').glob('*acquisition*.json')):
   obj=read(p);key=next((k for k in ['records','files','downloaded'] if isinstance(obj.get(k),list)),None) if isinstance(obj,dict) else None;items=obj[key] if key else obj if isinstance(obj,list) else []
   for item in items:
    if not isinstance(item,dict) or not item.get('path') or not item.get('sha256'):continue
    path=Path(item['path']);candidates=[d/path,R/path,p.parent/path];found=[x.resolve() for x in candidates if x.is_file() and x.resolve().is_relative_to(R.resolve())]
    if found:
     q=found[0];h=digest(q);acquisitions.append({'manifest':p.relative_to(R).as_posix(),'path':q.relative_to(R).as_posix(),'status':'present_hash_match' if h==item['sha256'] else 'present_hash_mismatch','sha256':h})
    else:acquisitions.append({'manifest':p.relative_to(R).as_posix(),'recorded_relative_path':str(path).replace('\\','/'),'status':'recorded_file_not_found_requires_review'})
  print('Audited retained family',d.name,len(own_models),flush=True)
 frozen=read(V23/'results/frozen.json');direct=[]
 for n in ACTIVE:
  expected=frozen['models'][Path(n).name] if n.startswith('alignment_v23/') else frozen['dependencies'][n];assert digest(R/n)==expected;direct.append({'path':n,'sha256':expected,'parent':PARENTS[n]})
 report={'scope':'Project-owned research only; no deletion performed. Counts exclude caches/renders and can include masks/duplicates; not unique training-photo counts.','v23_direct_trained_checkpoints':direct,'warm_start_edges':PARENTS,'families':inventories,'artifacts':artifacts,'acquisition_records':acquisitions,'source_evidence':evidence,'same_pretrained_filename_is_not_dataset_training':'lego_mad_v2/weights/resnet18-f37072fd.pth is upstream ImageNet, not a MAD-trained checkpoint.','application_default_research_enabled':False,'guide_approval':'UnavailableAnalyzer; all research can_advance=false','deleted_files_in_this_audit':0,'retention_summary':{s:sum(a['status']==s for a in acquisitions) for s in ['present_hash_match','present_hash_mismatch','recorded_file_not_found_requires_review']},'all_past_deletions_provable':False}
 dump(ROOT/'results/lineage-audit.json',report);print('Retention audit',report['retention_summary'],flush=True)
if __name__=='__main__':main()
