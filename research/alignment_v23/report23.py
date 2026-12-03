from utils23 import *
def main():
 per=read(ROOT/'results/per-image-metrics.json');ranklines=[]
 for bench in ['new15','legacy18']:
  values={v:float(np.mean([r['ranked_region_iou'] for r in per[v] if r['benchmark']==bench])) for v in ['v22','v23']};ranklines.append(f"- {bench}: 정렬 수용 전 영역1위 평균IoU v22 {values['v22']:.3f}→v23 {values['v23']:.3f}")
 metrics=read(ROOT/'results/metrics.json')['methods'];region=torch.load(ROOT/'results/region.pt',weights_only=True,map_location='cpu');pose=torch.load(ROOT/'results/pose.pt',weights_only=True,map_location='cpu');rt=read(ROOT/'results/region-training.json');pt=read(ROOT/'results/pose-training.json');prep=read(ROOT/'results/preparation.json');tables=[]
 for b,title in [('legacy18','복잡한 제품18종·288장'),('new15','무작위 구조물15종·300장')]:
  lines=[f'### {title}','', '| 방법 | 선택 영역IoU | 정렬 수용 | 정확5px | 잘못 수용>10px | 전체 사진 중 정확 수용 |','|---|---:|---:|---:|---:|---:|']
  for v in ['v20','v21','v22','v23_old_whole_gate','v23']:
   m=metrics[v][b]['all'];lines.append(f"| {v} | {m['region_iou']:.3f} | {m['accepted']} | {m['object_precise5']} | {m['object_bad10']} | {100*m['correct_accept_recall5']:.1f}% |")
  tables.append('\n'.join(lines))
 a=metrics['v23']['legacy18']['all'];b=metrics['v22']['legacy18']['all'];dev=region['development'];text=f'''# 실제 후보 학습과 전체 형상 판단 수정 v23

2026-11-29 KST. 이전 실패 원인을 설명하는 데서 멈추지 않고 실제 학습 목표와 실행 경로를 수정했습니다. **자동 승인·앱 기본 모델로 승격하지 않았습니다.** 알려진 정상 메시와 RGB를 받는 연구 정렬 모델이며 누락·오접기 판정 모델이 아닙니다.

복잡한 제품의 v22→v23 결과는 선택 영역IoU {b['region_iou']:.3f}→{a['region_iou']:.3f}, 정확한 정렬 수용 {b['object_precise5']}→{a['object_precise5']}건, 잘못된 정렬 수용 {b['object_bad10']}→{a['object_bad10']}건입니다. 잘못 수용과 정확 수용을 함께 판단해야 합니다. 전체 거부만으로 좋아졌다고 평가하지 않습니다.

**v22의 악화를 상당 부분 회복했지만 범용 해결은 아닙니다.** 영역IoU는 v21의0.475와 비슷한 수준까지 돌아왔고, 복잡한 제품288장 중 정확한 정렬은30장입니다. 영역IoU<0.1인35장도 남아 있습니다. 단순 구조물의 정확 정렬은272→280/300장, 잘못 수용은1건으로 유지됐습니다. 앱 자동 승인에 연결하지 않았습니다.

## 원인에 대응한 수정

- **학습 후보와 실행 후보의 불일치:** 기존 v22는 정답 마스크로 잘라 놓은 전체 물체를 다른 객체와 구별했습니다. 실제 실행에서는 SAM의 부분 부품과 배경이 들어왔습니다. v23은 실제 고정 SAM/기존 검출기가 만든 후보에 직접 감독을 줍니다. `coverage=교집합/목표 전체`, `purity=교집합/후보 전체`, `IoU=교집합/합집합`을 따로 예측하고, 사진 안 후보 순위를 함께 학습합니다. 작은 정확한 부품도 coverage가 낮으므로 전체 대상의 정답으로 취급하지 않습니다.
- **crop 확대 시 전체 크기 정보 소실:** 기존 특징과 정상 모델288개 렌더의 대응뿐 아니라 원본 사진에서의 면적, 검출 전경을 덮는 비율, 후보 윤곽과 렌더 윤곽의 일치를 입력합니다. 단순히 후보를 가장 크게 고르는 규칙은 아닙니다.
- **전체 검증 점수의 도메인 차이:** 고정된 v22 점수0.8만으로 거부하는 경로를 바꿨습니다. 실제 matcher가 생성한 자세 후보에 대해 메시 전체 투영과 예측 영역의 양방향 겹침, 경계 거리, 전체 표면의 특징 일치 분포와 낮은 구역 점수를 함께 씁니다. 일부 대응점 잔차만으로 통과시키지 않습니다. 정렬 판단망과 수용 기준은 개발 자료에서 선택했습니다.
- 작품별 후보 수와 관계없이 균등하게 기여하도록 손실 가중치를 맞췄습니다. 학습 중30% 후보의 외관 점수 묶음을 가려 기존 검증 점수 하나에 의존하는 것을 줄였습니다. 사진을 새로 생성한 것이 아니라 특징 입력에 dropout을 적용한 것입니다.
- **과장 방지:** 이번에는 시각 특징 추출기·SAM·국소 대응 CNN을 고정하고 새 판단 신경망 두 개를 GPU로 학습했습니다. CNN 전체를 다시 미세조정했다고 주장하지 않습니다. 전체 사진의 실제 조립 누락 여부나 종이접기 오접기 정답으로 학습한 것도 아닙니다.

## 데이터·GPU 학습

[MobileBrick 공식 공개 자료](https://github.com/ActiveVisionLab/MobileBrick)의 기존 학습100객체·개발20객체를 유지했습니다. 학습 사진200장(객체별2장), 개발80장(객체별4장)을 경로 해시로 고정 선택했습니다. 새 원본 다운로드0장입니다. 실제 후보 총{prep['proposals']:,}개를 준비했습니다. 정확한 후보 coverage/purity는 이 학습·개발 자료의 공개 마스크에서만 만들었습니다. 원본 수가 많아졌다고 주장하지 않습니다.

- 영역 판단망: {rt['parameters']:,}파라미터,40epoch, GPU 학습/개발 평가 {rt['seconds']:.1f}초, 선택 epoch{region['epoch']}. 준비된 crop 검색이 아니라 **실제 후보 선택**으로 평가했습니다. 개발80장의 v22 순위 평균IoU {dev['v22_rank_iou']:.3f}→v23 {dev['selected_iou']:.3f}, IoU≥0.5 {dev['iou_half']}/80장입니다.
- 정렬 판단망: {pt['parameters']:,}파라미터,60epoch, GPU 학습/개발 평가 {pt['seconds']:.1f}초, 선택 epoch{pose['epoch']}. 학습100객체 각1장에 대한 실제 대응기 후보 {pt['train_candidates']:,}개를 사용했습니다. 정확5px 후보 {pt['train_good5']}, 오류10px 이상 후보 {pt['train_bad10']}개입니다. 이는 조립 오류가 아니라 정렬 오차 라벨입니다.
- 개발 기준: 정확5px 수용−4×오류10px 초과 수용−중간오차 수용. 최종 기준 {pose['policy']['threshold']:.3f}, 메시가 화면 안에 있는 비율≥0.75, 양의 깊이 비율≥0.99. 점수는 보정된 확률이라는 보장이 없습니다. 단일 초기값입니다.
- GPU: {rt['gpu']}. 위 학습 시간에는 후보 생성·메시 렌더링·특징 추출·전체 시험 시간이 들어가지 않습니다. 작은 판단망을 학습하므로 이전 CNN 미세조정과 학습 시간이나 범위가 다릅니다.

학습·개발·시험 객체/파일/픽셀 분리 검사를 통과했습니다. 기존 공개 데이터와 사전학습 SAM의 원래 학습 자료 중복까지 독립 감사한 것은 아닙니다.

시험을 열기 전 개발 검증에서 처음 기준은 틀린 개별 후보10.66%를 수용하는 문제가 발견됐습니다. 후보 전체의95백분위 기준을 거쳐, 최종적으로 사진마다 정확/중간 후보를 제거한 **틀린 후보만 남은 가상 상황**의 최대 점수95백분위를 최소 기준으로 삼았습니다. 이런 개발 가상 상황은 실제 오조립 사진이 아닙니다. 최종 개발의 틀린 개별 후보 수용률은 {pose['policy']['bad_candidate_accept_rate']*100:.2f}%, 틀린 후보만 남은 묶음 수용률은 {pose['policy']['wrong_only_pool_accept_rate']*100:.2f}%입니다. 정상 개발80장에서는 정확5px {pose['policy']['good5']}건, 오류10px 초과 {pose['policy']['bad10']}건입니다.

개발 기준 수정에 따라 동일 초기값의60epoch 학습을3회 재현했고 이전 모델/기준도 `initial-*`, `candidate-floor-*`로 보존했습니다. 연속180epoch 학습이나 서로 다른3개 독립 실험으로 세지 않습니다. 최종 선택 epoch가1인 것도 숨기지 않습니다. 더 오래 학습한 모델보다 개발의 최상위 자세 선택 기준이 나았기 때문입니다. 이 선택이 새로운 출처에서도 최선이라는 보장은 없습니다.

## 고정 후 비교

모델·추론 코드·의존성·기준을 고정한 후588장 전체 예측을 먼저 저장하고, 그 뒤에 시험 정답을 열었습니다. 시험 mask/pose/intrinsic/depth 접근 시도0건입니다. 시험 정답으로 재학습하거나 임계값을 바꾸지 않았습니다. 알려진 정상 메시와 사진만 추론 입력으로 쓰며, 카메라 초점거리는 기존 학습 자료 중앙값입니다.

**기존에 반복 평가한 동일588장입니다. 새 독립 평가가 아니며, 반복 실험의 적응 편향 한계가 남습니다.**

{(chr(10)*2).join(tables)}

{chr(10).join(ranklines)}

`v23_old_whole_gate`는 v23과 같은 새 영역·정렬 후보를 쓰되 기존 v22 검증 점수와 고정 기준을 유지한 대조군입니다. v23과의 차이는 새 정렬 판단망과 보강된 개발 기준을 함께 바꾼 효과입니다. 임계값 변경만의 기여를 따로 입증한 실험은 아닙니다. v22 자체는 원래 추가 영역2개를 쓰므로 이 대조군과 후보 구성이 다릅니다.

5px/10px는 실제 객체 bbox 긴 변224px로 정규화한 메시 정점 평균 투영 오차입니다. 5~10px 사이는 두 열에 포함하지 않습니다. v20은 정밀 정렬 수용 자체가0건입니다. 영역IoU는 최종 선택 마스크이며, 정렬 거부 시에는 영역 판단망의1위 후보입니다. 전부 거부해서 잘못 수용만 줄이는 효과를 드러내기 위해 정확 수용률도 표기했습니다. 거부된 사진의 방향값은 v21 참고값으로 돌아가며 승인된 자세로 해석하면 안 됩니다. 이2D 지표가 정확한6D 자세·AR 품질·실제 부품 누락 recall을 보장하지 않습니다.

## 채점 후 남은 실패 확인

복잡한 제품의 잘못 수용6건은 모두Bridge에서 발생했고, 정답에 대한 회전 차이는약177~180°였습니다. 선택 영역은 실제 객체와IoU약0.82~0.84로 겹쳤습니다. 즉 이6건은 대상을 전혀 못 찾은 경우와 다릅니다.

정상CAD에는 정점 색상이 없었습니다. CAD 자체를Y축으로180° 돌려3,000개 표면 샘플을 비교하니 양방향 최근접 거리 평균은모델 지름의0.81%였습니다(X/Z축180°는약8.3%). 거의 같은 형상으로 보이는 반대 방향을 구별하기 어려운 구조라는 증거입니다. 실제6건의 대응 정점 거리와 최근접 표면 거리도 크게 달랐습니다. 이 검사는 근사 대칭 진단이며 정확한 대칭을 증명하거나6건을 정답으로 바꿔 세는 검사가 아닙니다. **기존 투영 오차 지표와 실패6건은 그대로 유지했습니다.** 상세는 `results/symmetry-diagnosis.json`에 있습니다.

이런 방향 모호성에는 학습 횟수만 늘리는 것으로 없는 기준 방향 정보가 생기지 않습니다. 색/재질과부품ID가 있는 정상 모델, 정상 모델과 연결된 기준 방향 사진 또는 식별 가능한 기준 부품이 필요합니다. `source/canonical-reference-template.json`에 준비 필드를 남겼습니다. 서로 다른 방향에서도 완전히 대칭이면 사진을 더 찍는 것만으로는 기준 방향을 확정할 수 없으므로, 방향이 모호하다는 출력과 재확인 흐름도 별도로 검증해야 합니다. 이번 고정 모델에 시험 사례별 예외를 넣거나Bridge만 다르게 처리하지 않았습니다.

## 실행·검증·남은 문제

프로젝트 루트의 기존 CUDA 환경에서:

```powershell
.venv-gpu/Scripts/python.exe research/alignment_v23/predict23.py <사진> --mesh <정상_삼각형메시.ply>
```

입력 메시 형식은 binary little-endian 삼각형PLY입니다. 추론 중 외부 다운로드/업로드가 없습니다. 모든 출력 `can_advance=false`입니다. 정규화 메시의 translation을 Unity 월드 좌표로 직접 넣지 말아야 하며, 원래 메시 좌표계의 카메라 위치는 `center + diameter * (-R.T @ translation)`입니다. 실제 기기 카메라 보정·Unity/ARCore 좌표 변환·실기기 테스트는 별도입니다.

재현 순서: `prepare_regions23 → audit23 → check23 → train_regions23 → prepare_poses23 → train_poses23 → freeze23 → evaluate23 → score23 → verify23`. 원본 v19~v22 데이터·모델이 필요합니다. 전체/부분/배경/과대 영역의 coverage/purity 통제 검사를 통과했으며 실제 사진 성능 검사와 구별했습니다. v20~v22 배포 파일과 고정 모델은 변경하지 않았습니다.

여전히 복잡한 제품/가림/대칭의 새 촬영 출처와 실제 카메라를 통한 독립 검증이 필요합니다. 정상 형상 불일치는 가림·정렬 실패·실제 누락을 구별하지 못합니다. 실제 누락/오접기 데이터와 종이접기 접기 동작은 별도이며, 작품을 임의로 확정하지 않았습니다. 이번 수정만으로 모든 레고·종이접기 오류를 분석할 수 있다고 주장하지 않습니다.

## 개인정보와 저장 자료

관련 없는 PC 파일, 개인 사진, 이름·이메일·계정을 사용하지 않았습니다. 외부 학습·추적·업로드 없이 이 PC에서 처리했습니다. 알려진 사용자 식별자 검사0건이며 모든 임의 개인정보의 완전 탐지를 보장하는 검사는 아닙니다. 공유 보관 파일은 원본 사진/메시/카메라 정답/캐시/로그/환경을 제외합니다. `source/selected.json`은 카메라 정답을 포함할 수 있어 배포에서 제외합니다. 기존 공개 출처·라이선스 고지는 보존합니다.

핵심 기록: `protocol.json`, `results/data-audit.json`, 두 학습history, `results/development-policy.json`, `results/frozen.json`, `results/test-complete.json`, `results/metrics.json`, `results/verification.json`.
'''
 (R.parent/'docs/proposal-support-v23.md').write_text(text,encoding='utf-8');p=R.parent/'README.md';s=p.read_text(encoding='utf-8');prefix='- [실제 후보·전체 형상 판단 수정 v23]';s='\n'.join(x for x in s.split('\n') if not x.startswith(prefix));entry=f"{prefix}(docs/proposal-support-v23.md): 실제 검출 후보의 coverage/purity/IoU와 실제 정렬 후보를 GPU 학습. 복잡한 제품 v22→v23 영역IoU {b['region_iou']:.3f}→{a['region_iou']:.3f}, 정확 정렬 {b['object_precise5']}→{a['object_precise5']}, 잘못 수용 {b['object_bad10']}→{a['object_bad10']}. 반복 평가이며 자동 승인은 없습니다.\n";p.write_text(s.replace('## 먼저 볼 문서\n','## 먼저 볼 문서\n\n'+entry,1),encoding='utf-8');print('v23 report and README updated',flush=True)
if __name__=='__main__':main()
