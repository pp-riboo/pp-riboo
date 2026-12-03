"""Fixed-primary foreground/reference experiment; preserve all prior artifacts."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from PIL import Image
from predict import FeatureEncoder, extract_views, scores_for_views, METHODS

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
OLD = ("Elephant", "Parrot", "Pig")
NEW = ("Scorpion", "Unicorn")
ALL = OLD + NEW
SEED = 20261127


def write(path, value): path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
def relative(path): return str(path.relative_to(PROJECT))


def auc(labels, scores):
    labels = np.asarray(labels, bool); scores = np.asarray(scores, float)
    positive, negative = scores[labels], np.sort(scores[~labels])
    if not len(positive) or not len(negative): return None
    return float(np.mean((np.searchsorted(negative, positive, "left") + np.searchsorted(negative, positive, "right")) / (2 * len(negative))))


def summarize(rows, method):
    labels = [row['label'] for row in rows]
    values = [row['methods'][method] for row in rows]
    predicted = [value['distance'] > value['threshold'] for value in values]
    tp = sum(y and p for y, p in zip(labels, predicted)); fn = sum(y and not p for y, p in zip(labels, predicted))
    fp = sum(not y and p for y, p in zip(labels, predicted)); tn = sum(not y and not p for y, p in zip(labels, predicted))
    error_f1 = 2 * tp / max(1, 2 * tp + fp + fn); normal_f1 = 2 * tn / max(1, 2 * tn + fp + fn)
    decisions = Counter(value['decision'] for value in values)
    return {'samples':len(rows), 'normal':tn + fp, 'missing':tp + fn,
        'image_auroc':auc(labels, [value['distance'] for value in values]),
        'error_f1':error_f1, 'macro_f1':(error_f1 + normal_f1) / 2, 'error_recall':tp / max(1, tp + fn),
        'normal_false_positive_count':fp, 'normal_false_positive_rate':fp / max(1, tn + fp),
        'raw_confusion_rows_truth_columns_pred':[[tn,fp],[fn,tp]],
        'error_as_normal_candidate':sum(y and value['decision']=='normal_candidate' for y,value in zip(labels,values)),
        'suspected_error_recall':sum(y and value['decision']=='suspected_error' for y,value in zip(labels,values)) / max(1,sum(labels)),
        'coverage':sum(value['decision']!='uncertain' for value in values)/len(rows), 'decisions':dict(decisions)}


def result(distance, threshold, override=None):
    decision = 'suspected_error' if distance >= 1.2 * threshold else 'normal_candidate' if distance <= .8 * threshold else 'uncertain'
    return {'distance':float(distance), 'threshold':float(threshold), 'decision':override or decision}


@torch.inference_mode()
def coreset(patches):
    # Same candidate limit/projection/seed/selection as the archived v2 algorithm.
    generator = torch.Generator().manual_seed(SEED)
    if len(patches) > 16000: patches = patches[torch.randperm(len(patches), generator=generator)[:16000]]
    points = patches @ (torch.randn(patches.shape[1],64,generator=generator)/8)
    norms = (points * points).sum(1)
    center = int(((points-points.mean(0))**2).sum(1).argmax())
    nearest = torch.full((len(points),),float('inf')); selected=[]
    for _ in range(min(1024,len(points))):
        selected.append(center)
        distance = (norms + norms[center] - 2 * (points @ points[center])).clamp_min(0)
        nearest = torch.minimum(nearest,distance); nearest[selected]=-1; center=int(nearest.argmax())
    return patches[selected].contiguous()


@torch.inference_mode()
def baseline_score(views, fitted):
    distances=(1-views['full'] @ fitted['patch_bank'].T).min(1).values.clamp_min(0)
    global_distance=float((1-views['full_global'] @ fitted['global_bank'].T).min().clamp_min(0))
    return float(torch.quantile(distances,.99)),global_distance


def integrity(splits, output):
    files, pixels = defaultdict(list),defaultdict(list); records=[]
    for category, groups in splits.items():
        for group, paths in groups.items():
            for path in paths:
                source=PROJECT/path
                file_sha=hashlib.sha256(source.read_bytes()).hexdigest()
                with Image.open(source) as image: pixel_sha=hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()
                entry={'category':category,'split':group,'path':path,'file_sha256':file_sha,'pixel_sha256':pixel_sha}
                records.append(entry);files[file_sha].append(entry);pixels[pixel_sha].append(entry)
    duplicates={name:[items for items in mapping.values() if len(items)>1] for name,mapping in [('file',files),('pixel',pixels)]}
    crossing={name:[items for items in groups if len({item['split'] for item in items})>1] for name,groups in duplicates.items()}
    write(output/'integrity.json',{'images':len(records),'duplicates':duplicates,'cross_split_duplicates':crossing,'records':records,
        'session_independence':'No physical-instance/session IDs; not established'})
    if any(crossing.values()):raise RuntimeError('Cross-split duplicates; stop before fitting/testing')


def paired(rows, categories):
    selected=[row for row in rows if row['category'] in categories]
    names=('image_auroc','error_f1','macro_f1','error_recall','normal_false_positive_rate','coverage','suspected_error_recall')
    values={method:{name:float(np.mean([summarize([r for r in selected if r['category']==category],method)[name] for category in categories]))
                    for name in names} for method in ('v2','foreground_bidirectional')}
    delta={name:values['foreground_bidirectional'][name]-values['v2'][name] for name in names}
    generator=np.random.default_rng(SEED);replicates=[]
    for _ in range(1000):
        differences=[]
        for category in categories:
            subset=[r for r in selected if r['category']==category]
            sampled=[]
            for label in (False,True):
                group=[r for r in subset if r['label']==label]
                sampled.extend(group[int(index)] for index in generator.integers(0,len(group),len(group)))
            differences.append(summarize(sampled,'foreground_bidirectional')['image_auroc']-summarize(sampled,'v2')['image_auroc'])
        replicates.append(float(np.mean(differences)))
    return {'macro_by_category':values,'paired_primary_minus_v2':delta,
        'paired_image_bootstrap_auroc_delta_95_interval':np.quantile(replicates,[.025,.975]).tolist(),
        'bootstrap_warning':'Image resampling does not account for repeated physical object/session dependence; descriptive only.'}


def main():
    torch.set_num_threads(2); started=time.monotonic()
    output=ROOT/'results';output.mkdir(exist_ok=True)
    if (output/'confirmation-started.json').exists():raise RuntimeError('New external confirmation already started; refusing a test-driven rerun')
    if not (ROOT/'acquisition.json').exists():raise RuntimeError('Verified acquisition must finish first')
    old_split=json.loads((ROOT.parent/'lego_mad_v2/results/split.json').read_text())
    splits={category:{group:[relative(ROOT.parent/'lego_mad_v2'/path) for path in paths] for group,paths in old_split[category].items()} for category in OLD}
    for category in NEW:
        data=ROOT/'real/MAD-Real'/category
        normals=sorted((data/'train/good').glob('*.jpg'),key=lambda p:int(p.stem))
        tests=sorted((data/'test/good').glob('*.jpg'))+sorted((data/'test/Missing').glob('*.jpg'))
        splits[category]={'fit':[relative(p) for p in normals[:-10]],'calibration':[relative(p) for p in normals[-10:]],'test':[relative(p) for p in tests]}
    assert sum(len(splits[c]['test']) for c in OLD)==73 and sum(len(splits[c]['test']) for c in NEW)==54
    write(output/'split.json',splits);integrity(splits,output)
    state=torch.load(ROOT/'weights/resnet18-f37072fd.pth',map_location='cpu',weights_only=True)
    encoder=FeatureEncoder(state);categories={};new_baselines={};fit_reports={}
    for category in ALL:
        centers=[];foregrounds=[];globals_=[];full=[];full_globals=[];views_metadata=[]
        for index,path in enumerate(splits[category]['fit']):
            with Image.open(PROJECT/path) as image:views=extract_views(encoder,image)
            centers.append(views['center']);foregrounds.append(views['foreground']);globals_.append(views['global'])
            if category in NEW:full.append(views['full']);full_globals.append(views['full_global'])
            views_metadata.append({key:views[key] for key in ('box','foreground_fraction','fallback','cropped_fallback')})
            print('fit',category,index+1,len(splits[category]['fit']),flush=True)
        fitted={'center_bank':coreset(torch.cat(centers)),'foreground_bank':coreset(torch.cat(foregrounds)),
                'references':foregrounds,'reference_globals':torch.cat(globals_)}
        if category in NEW:
            new_baselines[category]={'patch_bank':coreset(torch.cat(full)),'global_bank':torch.cat(full_globals)}
        calibration={method:[] for method in METHODS};baseline_calibration=[]
        for path in splits[category]['calibration']:
            with Image.open(PROJECT/path) as image:views=extract_views(encoder,image)
            scores,_=scores_for_views(views,fitted)
            for method in METHODS:calibration[method].append(scores[method])
            if category in NEW:baseline_calibration.append(baseline_score(views,new_baselines[category])[0])
        fitted['thresholds']={method:float(np.quantile(scores,.95)) for method,scores in calibration.items()}
        if category in NEW:new_baselines[category]['threshold']=float(np.quantile(baseline_calibration,.95))
        categories[category]=fitted
        fit_reports[category]={'fit_count':len(centers),'calibration_count':10,'thresholds':fitted['thresholds'],
            'calibration_scores':calibration,'baseline_calibration_scores':baseline_calibration,'fit_foreground':views_metadata}
        write(output/'fit-report.json',fit_reports)
        print('calibrated',category,fitted['thresholds'],flush=True)
    checkpoint=output/'foreground-reference.pt'
    torch.save({'backbone_state':state,'categories':categories,'primary_method':'foreground_bidirectional'},checkpoint)
    torch.save({'backbone_state':state,'categories':new_baselines},output/'v2-refit-new-categories.pt')
    old_checkpoint=torch.load(ROOT.parent/'lego_mad_v2/results/normal-coreset.pt',map_location='cpu',weights_only=True)
    old_rows=json.loads((ROOT.parent/'lego_mad_v2/results/evaluation.json').read_text(encoding='utf-8'))['rows']
    lookup={(row['category'],Path(row['image']).parent.name,Path(row['image']).name):row['v2'] for row in old_rows}
    write(output/'confirmation-started.json',{'at_utc':datetime.now(timezone.utc).isoformat(),
        'protocol_sha256':hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest(),
        'predictor_sha256':hashlib.sha256((ROOT/'predict.py').read_bytes()).hexdigest(),
        'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'primary_fixed_before_evaluation':'foreground_bidirectional'})
    rows=[]
    for category in ALL:
        for path in splits[category]['test']:
            source=PROJECT/path
            with Image.open(source) as image:
                views=extract_views(encoder,image)
                image_quality=float(np.asarray(image.resize((64,64))).std())
            scores,reference_ids=scores_for_views(views,categories[category])
            methods={method:result(score,categories[category]['thresholds'][method]) for method,score in scores.items()}
            if category in OLD:
                archived=lookup[(category,source.parent.name,source.name)]
                methods['v2']=result(archived['distance'],old_checkpoint['categories'][category]['threshold'],archived['decision'])
            else:
                score,global_distance=baseline_score(views,new_baselines[category])
                methods['v2']=result(score,new_baselines[category]['threshold'],'uncertain' if image_quality<8 or global_distance>.65 else None)
            rows.append({'category':category,'cohort':'exploratory_reused_test' if category in OLD else 'fresh_category_confirmation',
                'image':path,'label':source.parent.name=='Missing','methods':methods,'reference_ids':reference_ids,
                'foreground_box':views['box'],'foreground_fraction':views['foreground_fraction'],'fallback':views['fallback']})
            print('test',category,source.parent.name,source.name,methods['foreground_bidirectional']['distance'],flush=True)
        write(output/'evaluation-partial.json',rows)
    per_category={category:{method:summarize([r for r in rows if r['category']==category],method) for method in ('v2',)+METHODS} for category in ALL}
    report={'primary_method':'foreground_bidirectional','selection':'fixed before all new test results; no post-test winner selection',
        'per_category':per_category,'exploratory_73':paired(rows,OLD),'new_confirmation_54':paired(rows,NEW),
        'runtime_decision':'always uncertain; raw method thresholds above are research evaluation only',
        'elapsed_seconds':time.monotonic()-started,'rows':rows}
    write(output/'evaluation.json',report)
    limitations=[
        'MAD-Real 5종의 정상 참고 사진을 이용한 연구입니다. 실제 앱 작품 선정·제품 인식·조립 승인이 아닙니다.',
        '기존3종73장은 이전 결과를 본 탐색 비교이며, 새2종54장만 방법 고정 후 확인했습니다.',
        '새 범주도 같은 공개 자료에서 정상 메모리를 새로 학습한 비교입니다. 새 촬영 기기·세션 일반화 검증이 아닙니다.',
        '전경은 특징 기반 추정이고 정답 마스크가 아닙니다. 시점·배경·가림·크기 변화에 실패할 수 있습니다.',
        '점수는 정상 참고 사진과의 거리이며 확률·부품ID·수정방법·정밀오류위치가 아닙니다. 모든 판단을 보류합니다.',
        'CC BY-NC-SA4.0 비상업 연구 자료이며 사전학습 가중치의 별도 조건도 유지합니다.'
    ]
    manifest={'id':'lego-mad-v3','title':'레고 정상 시점·전경 비교 연구 v3','domain':'lego_mad_real_v3',
        'model_version':'resnet18-foreground-bidirectional-v3','data_version':'MAD-Real-five-categories-normal-reference-20261127',
        'checkpoint':checkpoint.name,'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'license':'CC-BY-NC-SA-4.0 dataset/derived memory; torchvision/ImageNet backbone terms',
        'expected_state_ids':list(ALL),'context_label':'검사할 레고 종류 (조립 단계 번호 아님)',
        'decision_policy':'scores_only_pending_independent_physical_validation','can_advance':False,
        'evaluation_scope':'public_dataset_research_only','limitations':limitations}
    write(output/'manifest.json',manifest)
    print(json.dumps({key:report[key] for key in ('exploratory_73','new_confirmation_54')},indent=2),flush=True)

if __name__=='__main__':main()
