from common import *
from decision import aggregate
def main():
    out=ROOT/'results';mainmetrics=read(out/'lego/metrics.json');cycle=read(out/'cycle/metrics.json');replicas=read(out/'replicas/metrics.json');audit=read(out/'common-pixel-audit.json')['by_category']['Pig'];quality=read(out/'lego/synthetic-quality.json');v8all=read(R/'recall_v8/results/lego/comparison.json');v8=v8all['arms']['v8_retrained_development_threshold']['full_raw'];v10=read(R/'generalization_v10/results/lego/metrics.json')['tuned_last_block'];v11=read(R/'correspondence_v11/results/followup/metrics.json');names={'matched_real':'v12 기존 국소 대응','preserve_real':'v12 차이 전부 보존','preserve_replace_sim':'보존+실사진25% 대체','preserve_add_sim':'보존+합성 추가','preserve_filter_sim':'보존+정렬 합격 합성','preserve_guard_sim':'보존+합성 학습 충돌 조절','anchor_only':'후속 원래 참조만','cycle_real':'후속 선택적 왕복 대응','cycle_guard_sim':'후속 왕복 대응+합성 조절'};allmodels={**{k:v for k,v in mainmetrics.items() if isinstance(v,dict)},**{k:v for k,v in cycle.items() if isinstance(v,dict)}}
    def tableline(label,m,loc):return f"| {label} | {m['hits']}/124 | {m['false_alarms']}/30 | {m['macro_f1']:.4f} | {m['category_mean_auc']:.4f} | {loc:.4f} |"
    lines=[tableline('v8 유지',v8,.1298529),tableline('v10',v10,v10['mean_positive_iou']),tableline('v11 정상 보정',v11['conditioned_real'],v11['conditioned_real']['positive_iou']),tableline('v11 정상 보정+합성',v11['conditioned_plus_sim'],v11['conditioned_plus_sim']['positive_iou'])]+[tableline(names[k],m,m['positive_iou']) for k,m in allmodels.items()];table='\n'.join(lines)
    oldpig=[r for r in v8all['rows']['v8_retrained_development_threshold'] if r['category']=='Pig'];oldloc=float(np.mean([r['mask_iou_at_half'] for r in oldpig if r['label']]));v10rows=read(R/'generalization_v10/results/lego/tuned_last_block-predictions.json');v10pig=[r for r in v10rows if r['category']=='Pig'];v10loc=float(np.mean([r['iou'] for r in v10pig if r['label']]));pigm=[('v8',aggregate(oldpig),oldloc),('v10',aggregate(v10pig),v10loc),('v11 정상 보정',v11['conditioned_real']['by_category']['Pig'],v11['conditioned_real']['by_category']['Pig']['positive_iou']),('v11 정상 보정+합성',v11['conditioned_plus_sim']['by_category']['Pig'],v11['conditioned_plus_sim']['by_category']['Pig']['positive_iou'])]+[(f'v12 후속 초기값 {seed}',m,m['positive_iou']) for seed,m in sorted(replicas.items())]
    pigtable='\n'.join(f"| {label} | {m['hits']}/17 | {m['false_alarms']}/5 | {m['category_mean_auc']:.4f} | {loc:.4f} |" for label,m,loc in pigm);percat='\n'.join(f"| {cat} | {m['hits']}/{m['missing']} | {m['false_alarms']}/5 | {m['category_mean_auc']:.3f} | {m['positive_iou']:.3f} |" for cat,m in cycle['cycle_guard_sim']['by_category'].items())
    gradients={}
    for arm in ['preserve_add_sim','preserve_filter_sim','preserve_guard_sim']:
        rows=[]
        for p in (out/'lego').glob(arm+'-*-gradient.json'):rows+=read(p)
        gradients[arm]={'updates':len(rows),'conflict_fraction':float(np.mean([r['conflict'] for r in rows])),'median_synthetic_to_real_norm':float(np.median([r['synthetic_to_real_norm_before'] for r in rows]))}
    dump(out/'gradient-summary.json',gradients);proof=read(out/'verification.json');repeatproof=read(out/'replica-verification.json');selected=cycle['cycle_guard_sim'];decision={'promoted':False,'retained':'v8 research baseline','primary_candidate':'cycle_guard_sim','reason':'Pig improved versus v11 in the primary seed but initialization sensitivity remains; overall FP15/30 exceeds v8 FP4/30 and overallIoU0.0813<0.1299. No automatic general or Pig-only deployment.','test_reused':True,'replica_results_all_reported':True};dump(out/'promotion-decision.json',decision)
    text=f'''# 누락 신호 보존·합성 자료 오경보 분석 v12

2026-11-28. **국소 대응이 누락 신호를 지우는 현상은 크게 줄였습니다. 다만 최종 누락 판정은 여전히 불안정하고, 전체 성능은 v8보다 낮아 교체하지 않았습니다.** Pig의 초기 결과만 골라 성공으로 보고하지 않고 초기 가중치를 바꾼 반복 결과도 함께 기록합니다. Unity·AR·서버 승인 경로는 변경하지 않았습니다.

## 확인한 핵심 결과

- 동일한 Pig 오류 픽셀1,586개에서, 정상 대응 후 차이 신호가20%이상 줄어든 픽셀은 **v11의852개(53.7%) → 선택적 왕복 대응의27개(1.7%)**였습니다. 평균 오류 영역 코사인 차이도 원래0.3609, v11대응0.2642, 새대응0.3595로 원래에 가까워졌습니다. **이 비율은 누락 검출률이 아니라 입력 특징의 보존 진단입니다.**
- 합성 오류560장 중 약81.8%가 기존 정상 참조 정렬에 실패했습니다. 실사진 오류124장은12.9%였습니다. 실패한 대응을 identity로 사용하면서 누락 외의 시점 차이도 함께 학습할 수 있었습니다. 실제3D 정합 정답이 없으므로 모든 실패 항목이 잘못 대응됐다는 증거로 해석하지 않습니다.
- 후속 후보는 Pig 누락9/17건·정상 오경보1/5건입니다. v11 정상 보정은9/17건·5/5건이었습니다. 초기값을 두 번 더 바꾸자13/17건·2/5건,10/17건·4/5건으로 달라졌습니다. **정상5장뿐인 시험에서 오경보1건을 안정적인 성능으로 단정할 수 없습니다.**
- 후속 후보의 전체는44/124건 검출·15/30건 오경보·IoU0.0813으로, v8의44건·4건·0.1299보다 좋지 않습니다. v8 역시 연구용이며 실제 승인 모델은 아닙니다.

## 학습 범위와 분리

새 개인 자료나 원본 이미지는 받지 않았습니다. 이전 회차에서 검증한 공개 MAD-Real460장과 MAD-Sim14종의 학습 후보896장(정상336·누락560)을 재사용했습니다. 합성14종은 시험작품6종과 이름 기준으로 겹치지 않습니다. 작품 선정이나 초기 시연4종을 이번에 확정하지 않았습니다.

시험 작품과 다음 개발 작품의 정상·오류 사진은 모두 경사 학습에서 제외했습니다. 정상 참조와 작품별 정상10장은 추론용 지원 자료로만 사용했습니다. 따라서 참조 없는 완전한 zero-shot 판정이 아닙니다. v8은 제외 작품의 정상 사진을 경사 학습에 포함했으므로 v8과의 비교는 조건이 다른 참고 비교입니다. 같은154장의 역사적 시험 자료를 반복 사용했고, 후속·초기값 반복 실험은 앞 결과를 본 뒤 설계한 탐색입니다. 독립적인 새 작품·새 촬영 회차 시험으로 해석하지 않습니다.

GPU는CUDA GPUTiSUPER와Torch2.6.0+cu124입니다. **이번 회차는 사전학습 ResNet18을 고정하고96×96 차이 특징 위의3층 공간CNN11,905파라미터를 GPU 학습했습니다.** 대형 백본 전체를 다시 미세조정한 것으로 표현하지 않습니다. 본 실험36개, 선택적 왕복 대응 후속18개, Pig 초기값 반복2개로 총56개 체크포인트를 학습했습니다. 본 실험65.19초, 후속30.30초이며 고정 특징 캐시를 재사용한 소규모 학습 시간입니다.

## 누락 신호를 보존한 방식

먼저 원래 전역 정렬 참조의 차이와 v11국소 대응 후 차이 중 큰 값을 취했습니다. 이 방식은 입력 차이가 줄지 않는 것을 보장하지만 정상 시점 오차도 그대로 남겨 오경보가 늘었습니다. learned CNN의 최종 점수가 단조롭게 보존된다는 보장은 없습니다.

후속은 원래 참조를 유지하며 참조 사진을 다시 고르지 않습니다.96×96에서±1칸만 이동 후보로 보고, 정방향과 역방향 대응이 정확히 되돌아오는 위치만 보정합니다. 최선 후보와 차선 후보의 차이가0.003보다 크고, 후보 비용0.20미만이며, 원래 차이가0.25미만인 위치만 허용합니다. 원래 차이가 큰 의심 위치는 움직이지 않습니다. 모든 조건은 모델 시험 전에 `cycle-protocol.json`으로 고정했습니다.

이는 SIFT와2D 특징의 대응이며 실제 부품ID·3D 가시성 정답을 복원한 것은 아닙니다. 높은 차이의 점이 움직이지 않았음을 전 데이터에서 확인했지만, 깊은 특징의 주변 문맥이나 최종 CNN 출력을 보장하지는 않습니다. 오류 마스크는 아래 사후 진단에만 사용했고 대응 선택에는 사용하지 않았습니다.

## 합성 자료 분석과 학습 변경

정렬 합격과 유효 오류 영역 조건을 적용하면896장 중 **160장(정상58·오류102)**만 남습니다. 일부 작품은 한쪽 라벨만 남아 자료 구성도 바뀝니다. 필터 효과를 완벽한 정답 정제로 표현하지 않습니다. 원본 자료는 삭제하지 않았고, 사용 경로와 제외 경로를 기록했습니다.

기존 혼합은 실사진 학습량을25% 줄이는 효과도 있어, 이번에는 실사진192장/epoch를 유지하고 합성48장을 별도 보조 손실로 추가했습니다. 같은 작품별 학습 계획을 조건 간 공유했습니다. 대체 조건은144실사진+48합성, 추가 조건은192실사진+48합성으로 노출량과 손실 결합 방식이 함께 달라집니다. 이를 노출량 하나의 완전한 인과 실험으로 주장하지 않습니다.

별도 실사진/합성 기울기를 계산했을 때 필터 전 추가 조건은 **{gradients['preserve_add_sim']['conflict_fraction']*100:.1f}%**의 업데이트에서 방향이 충돌했습니다. 합성 기울기 크기 중앙값은 실사진의 **{gradients['preserve_add_sim']['median_synthetic_to_real_norm']:.2f}배**였습니다. 정렬 필터만 적용해도 충돌은{gradients['preserve_filter_sim']['conflict_fraction']*100:.1f}%로 남았습니다.

[Gradient Surgery 연구](https://arxiv.org/abs/2001.06782)를 참고해 합성 기울기 중 실사진과 반대인 성분을 제거하고, 크기를 실사진 기울기 이하로 제한했습니다. 실사진 기울기는 바꾸지 않았습니다. 이 구현은 실사진을 우선하는 단방향 변형이며 AdamW 적용 후 실제 손실이나 일반화가 좋아진다는 보장은 없습니다. 필터 없는 추가→필터 추가는IoU0.0598→0.0988로 개선됐지만 오경보20건은 그대로였고, 전체 차이 보존 조건에 충돌 조절까지 적용하면 오경보27건으로 오히려 악화됐습니다. **충돌을 제거했다고 성능이 자동으로 좋아지는 것은 아닙니다.**

## 전체 비교

누락124장·정상30장 전체의 원점수 판정입니다. 원래 정렬 실패23장은 실제CLI에서 재촬영을 요구하고 판정값은null입니다. 성공131장(누락108·정상23) 수치는 각metrics의`accepted_registration`에 따로 있습니다. 후속 최종 후보의 성공 부분은33/108건·오경보9/23건입니다. 보류 항목을 정상 정답으로 계산하지 않았습니다.

| 모델 | 누락 검출 | 정상 오경보 | Macro-F1 | 작품별 평균 AUC | 위치 IoU |
|---|---:|---:|---:|---:|---:|
{table}

모든 모델 선택과 임계값은 해당 개발 작품만 사용했습니다. F1을 정상 오경보율20%이하에서 선택하고, epoch는 위치IoU와Macro-F1 평균으로 선택했습니다. 같은 모델을 모든 조건에 공유하거나 시험 Pig 정답으로 임계값을 따로 맞추지 않았습니다. 다만 버전 간 설계는 이미 반복 시험 결과의 영향을 받았으므로 새 독립 검증이 필요합니다.

## Pig 상세와 초기값 반복

| 모델 | 누락 검출 | 정상 오경보 | AUC | 위치 IoU |
|---|---:|---:|---:|---:|
{pigtable}

초기값 반복은 데이터·샘플 순서·손실·개발셋 선택을 그대로 두고 모델 초기 가중치만 변경했습니다. 두 추가 모델을 모두 선택한 뒤 Pig를 평가했고, 가장 좋은 시험 초기값으로 교체하지 않았습니다. 결과 범위는 검출9~13건·오경보1~4건입니다. 세 초기값은 새 촬영 데이터가 아니므로 이 범위를 일반화 신뢰구간으로 취급하지 않습니다. v8보다 오류 위치IoU도 아직 낮습니다.

후속 기본 초기값의 나머지 작품 결과입니다.

| 작품 | 누락 검출 | 정상 오경보 | AUC | 위치 IoU |
|---|---:|---:|---:|---:|
{percat}

Pig만 좋아진 것을 여러 작품의 일반화 성공으로 해석하지 않습니다. 특히 Elephant·Parrot·Unicorn의 정상 오경보가 남아 있습니다.

## 실행과 검증

프로젝트 루트에서 기존 GPU 가상환경을 사용합니다. 정상 통계와 참조는 검사할 작품·기대 상태 및 체크포인트에 맞아야 합니다. 아래 기본 통계는 공개 Pig 연구용이며 새로운 작품의 성능을 보장하지 않습니다.

```powershell
.\\.venv-gpu\\Scripts\\python.exe research/preservation_v12/run.py verify
.\\.venv-gpu\\Scripts\\python.exe research/preservation_v12/verify_replicas.py
# 연구용 기본 후보; 기존 전역 정렬에 사용한 정상 참조1장 지정
.\\.venv-gpu\\Scripts\\python.exe research/preservation_v12/predict_cycle.py photo.jpg --reference normal.jpg --checkpoint research/preservation_v12/results/cycle/cycle_guard_sim-Pig.pt --normalization research/preservation_v12/results/cycle-normalization.json --support research/preservation_v12/results/cycle/cycle_guard_sim-normal-support.json
```

처음부터 재현하는 순서는`run.py prepare` → `run.py train` → `cycle.py` → `train_cycle.py` → `replicate.py`입니다. 완료된 결과는 덮어쓰기를 거부하므로 새 실험 버전에서 진행해야 합니다. `protocol.json`, `cycle-protocol.json`, `replica-protocol.json`에 조건과 사전 고정 시점을 기록했습니다. 본 학습 전 입력 감사에서 필터 조건을 추가했으며, 이전 준비 상태는`cache-preflight`와`results/preflight-*`로 보존했습니다.

총56개 모델, 점수1,430개·양성 위치 마스크1,150개 재계산, 실제 사진 CLI29건을 검증했습니다. 모델·임계값 선택 재현, 학습 제외 작품과 참조 경로 검사, 합성 품질 필터와 기울기 조절 검사, 잘못된 체크포인트 지원 통계 거부를 구현했습니다. 지원 통계는 체크포인트 해시로 연결합니다. 원래 정렬 실패는`missing_candidate=null`, 모든 출력은`uncertain`, `can_advance=false`입니다. 위치 최대점은 부품ID나 검증된 수정 방법이 아닙니다.

기존v8·v10·v11 공유ZIP 체크섬은 그대로입니다. 개인 사진 학습·계정 정보 제출·외부 추적·업로드를 하지 않았습니다. 생성 텍스트와 체크포인트 메타데이터에서 알려진 로컬 사용자명·프로필·컴퓨터명 일치0건입니다. 이는 알려진 문자열 검사이며 모든 유형의 개인정보 탐지 보장은 아닙니다. 공유묶음은 코드·선택 가중치·결과·이용조건만 포함하고 원본 사진·특징 캐시·가상환경·로그는 제외합니다.

## 남은 작업

입력 단계에서 누락 신호를 보존하는 문제와, 그 신호를 정상 시점 오차에서 구별하는 문제는 다릅니다. 후자는 아직 해결하지 못했습니다. 다음 평가는 반복한154장이 아닌, 같은 카메라에서 정상→부품 제거→복구를 찍은 묶음과 독립 제작 회차가 필요합니다. 가시성·잘못된 참조·배경/조명 변화만 있는 정상 사례를 분리해서 평가해야 합니다. 작품을 시연용으로 확정하기 전에도 다양한 작품으로 준비할 수 있습니다.

원본 공개 데이터와 사용조건은 [MAD 공식 저장소](https://github.com/EricLee0224/PAD), 이전 확보 기록은`research/correspondence_v11/acquisition.json`에 있습니다. MAD 데이터의 CC BY-NC-SA4.0 제한은 유지됩니다. 종이접기 실제 오접기 자료를 이번에 새로 확보하거나 학습한 것은 아니며, 그 모델은 여전히unavailable입니다.
'''
    (R.parent/'docs/preservation-v12.md').write_text(text,encoding='utf-8');readme=R.parent/'README.md';s=readme.read_text(encoding='utf-8');marker='## 공개 자료 학습 결과\n';intro='\n**v12는 누락 신호 보존을 개선했지만 전체 모델은 교체하지 않았습니다.** 같은 Pig 오류 픽셀에서 국소 대응이 차이를20%이상 줄이는 비율은53.7%→1.7%로 감소했습니다. 후속 후보는 Pig9/17건·정상오경보1/5건이지만, 초기값 반복에서는13건·2건과10건·4건으로 변동했습니다. 전체44/124건·오경보15/30건으로 v8보다 낮아 기존 모델을 유지합니다. GPU 공간CNN56개와 개인정보 제외 기록, 합성 자료 정렬 실패·학습 충돌 분석을 [v12 보고서](docs/preservation-v12.md)에 기록했습니다. 사전학습 백본은 고정했으며 실제 승인 기능에 연결하지 않았습니다.\n'
    if 'v12는 누락 신호 보존을 개선' not in s:s=s.replace(marker,marker+intro)
    readme.write_text(s,encoding='utf-8');print('REPORT WRITTEN',flush=True)
if __name__=='__main__':main()
