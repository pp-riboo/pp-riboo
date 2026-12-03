from utils24 import *

def main():
 metrics=read(ROOT/'results/metrics.json')['methods'];syn=read(ROOT/'results/synthetic-metrics.json')['methods'];det=torch.load(ROOT/'results/detector.pt',weights_only=True,map_location='cpu');reg=torch.load(ROOT/'results/region.pt',weights_only=True,map_location='cpu');before=read(ROOT/'results/detector-before.json');dt=read(ROOT/'results/detector-training.json');rt=read(ROOT/'results/region-training.json');diagnosis=read(ROOT/'results/post-score-diagnosis.json')['groups'];policy=read(ROOT/'results/development-policy.json')['selected'];tables=[]
 for benchmark,title in [('legacy18','복잡한 18제품 · 288장'),('new15','단순한 15구조물 · 300장')]:
  for version in ['v23','v24']:
   q=metrics[version][benchmark]['all'];tables.append(f"| {title} | {version} | {q['region_iou']:.4f} | {q['object_precise5']}/{q['count']} ({q['correct_accept_recall5']*100:.1f}%) | {q['object_bad10']} | {q['accepted']} | {q['abstained']} |")
 syntables=[]
 for condition,title in [('plain','단순 배경'),('clutter','복잡한 배경'),('occluded','가림'),('target_absent','대상 없음')]:
  for version in ['v23','v24']:
   q=syn[version][condition];syntables.append(f"| {title} | {version} | {q['count']} | {q['accepted']} | {q['good5'] if condition!='target_absent' else '해당 없음'} | {q['bad10'] if condition!='target_absent' else '수용 건수 전체가 오수용'} | {q['mean_visible_iou']:.3f} |")
 perobject=[]
 for benchmark in ['legacy18','new15']:
  for seq,b in metrics['v23'][benchmark]['by_sequence'].items():
   n=metrics['v24'][benchmark]['by_sequence'][seq];perobject.append(f"| `{seq}` | {b['count']} | {b['object_precise5']} → {n['object_precise5']} | {b['object_bad10']} → {n['object_bad10']} | {b['region_iou']:.3f} → {n['region_iou']:.3f} |")
 notes=[]
 for b,title in [('legacy18','복잡한 제품'),('new15','단순 구조물')]:
  d=diagnosis[b];notes.append(f"- {title}: v23 정확 정렬 중 {d['old_good_retained']}건 유지·{d['old_good_lost']}건 상실·새 정확 정렬 {d['new_good']}건. 기존 잘못 수용 {d['old_wrong_removed']}건 제거, 새 잘못 수용 {d['new_wrong']}건. 새 검출기 영역을 최종 선택한 사진 {d['new_detector_selected']}장.")
 report=f'''# 학습 자료 재사용·GPU 미세조정 v24

**결과: 과거 합성 자료의 영역 검출 능력은 회복했지만, 실사진 최종 정렬은 개선하지 못했습니다.** 복잡한 제품 정확 정렬 30→29건·잘못 수용 6→8건, 단순 구조물 정확 정렬 280→279건·잘못 수용 1건 유지입니다. v24를 v23 대체로 채택하지 않았습니다. 그렇다고 학습을 취소하거나 자료·체크포인트를 버린 것은 아닙니다. v24 가중치와 전체 결과는 별도 보존합니다.

## 학습·계승·앱 적용 구분

이전 데이터/모델 전체 감사는 [학습 계승 감사](training-lineage-v24.md)에 있습니다. 확인한 파일 38,870개의 저장 해시가 모두 일치했습니다. v23은 7개 학습 체크포인트와 고정 SAM을 조합하며, 종이접기·영상·옛 누락 판정 모델 전체를 합친 모델이 아닙니다. 이번 작업에서 기존 자료나 모델을 삭제하지 않았습니다.

| 구분 | v24 상태 |
|---|---|
| 실제 GPU 학습 | 검출 CNN 전체 미세조정 16 epoch + 영역 판단층 40 epoch 완료 |
| 초기값 계승 | 검출기는 v20, 판단층은 v23에서 시작 |
| 나머지 가중치 | v20 시점·v21 국소 대응·v22 비교/검증·v23 정렬 판단층·SAM을 그대로 사용; 이전 후보 보존을 위해 v23 영역 판단층도 로드 |
| 데이터 재사용 | 실사진 학습 3,429장 + SDG 학습 3,200장; 판단층 학습 400장 |
| 새로 검출기를 학습한 사진 | v22에서 받았지만 검출기에는 넣지 않았던 789장 |
| 원본 신규 다운로드 | 이번에는 0건; 보존된 공개 자료 재사용 |
| 실행 | 사진 + 알려진 정상 CAD를 입력하는 로컬 연구 CLI |
| 앱/API 적용 | 미등록. 기존 앱 모델·가이드 승인 경로를 교체하지 않음 |
| 자동 승인 | 항상 `can_advance=false` |

## 원인과 변경

1. 새 자료를 확보해도 모든 구성요소가 그 자료로 학습되지는 않았습니다. v22 추가 사진을 목표 비교 CNN은 학습했으나 기본 검출기는 v20 상태였습니다. 이번에 누락된 학습 기회를 보완했습니다. 학습 작품 수는 100종으로 그대로이며, 789장은 그 작품들의 추가 사진입니다. 복잡한 신규 작품 789종이 늘어난 것이 아닙니다.
2. v20 검출기가 과거 합성 영역 자료에서 낮은 성능을 보였습니다. 실사진과 과거 SDG를 함께 반복 학습해 이전 영역 검출 능력 회복을 시도했습니다.
3. 새 검출기로 기존 결과를 통째로 대체하면 실사진에서 손해를 볼 수 있어 기존 SAM/v20 후보와 v23이 선택한 영역의 정렬 후보를 보존하고 새 검출기 후보를 추가했습니다.
4. 실제 추론 후보를 학습하는 사진을 200→400장으로 확대했습니다. 기존 200장은 전부 포함하며 같은 80장 개발 자료만 모델 선택에 썼습니다.
5. 전체 형상 점수가 비슷한데 방향이 45° 넘게 다른 후보가 경쟁하면 보류하는 일반 규칙을 구현했습니다. 개발 자료에서 선택한 점수 차 기준은 **{policy['ambiguity_margin']}**입니다. 0이면 이 추가 보류 규칙은 최종 경로에서 꺼진 상태이며, 구현했다는 이유로 효과가 있었다고 주장하지 않습니다. 특정 시험 작품 이름으로 분기하지 않습니다.

실제 변경된 검출기 텐서는 **{len(det['changed_tensors'])}개**, 그중 시각 특징 추출부는 **{sum(k.startswith(('stem','layer')) for k in det['changed_tensors'])}개**입니다. 검출기는 {dt['parameters']:,}개 파라미터를 {dt['seconds']:.1f}초, 판단층은 {rt['parameters']:,}개 파라미터를 {rt['seconds']:.1f}초 학습했습니다. 이는 준비·렌더·후보 생성·평가 시간을 제외한 학습 루프 시간입니다. 작은 CNN과 이미 계산한 특징 위의 판단층이므로 대형 비전 모델 전체 학습 시간과 비교할 수 없습니다.

## 개발 자료 결과

| 동일 개발 입력 | v20 검출기 | v24 검출기 |
|---|---:|---:|
| 실사진 480장 영역 IoU | {before['real']['mean_iou']:.4f} | {det['development']['real']['mean_iou']:.4f} |
| SDG 400장 영역 IoU | {before['sdg']['mean_iou']:.4f} | {det['development']['sdg']['mean_iou']:.4f} |
| 실사진 배경 픽셀 오검출 비율 | {before['real']['background_fpr']*100:.3f}% | {det['development']['real']['background_fpr']*100:.3f}% |

양쪽 모두 같은 256px 전처리와 임계값 0.5로 비교했습니다. 검출기 선택 epoch는 {det['epoch']}, 영역 판단층은 {reg['epoch']}입니다. 판단층의 후보 선택 개발 IoU는 {read(ROOT/'results/region-before.json')['selected_iou']:.4f}→{reg['development']['selected_iou']:.4f}입니다. 실사진 성능 하락도 숨기지 않습니다. 영역 판단/정렬 단계까지 연결한 별도 비교가 아래에 있습니다.

정렬 개발 선택: 정확 5px {policy['good5']}/80, 잘못 수용 10px 초과 {policy['bad10']}/80, 수용 {policy['accepted']}/80. 선택 임계값 {policy['threshold']:.8f}, 화면 내 형상 비율 최소 {policy['min_frame']}. 개발 자료의 잘못된 후보 묶음 점수 95백분위수를 하한으로 사용했습니다.

## v23과 같은 실사진 588장 비교

이전부터 반복 사용한 정상 조립 MobileBrick 평가입니다. 새 독립 실사진 평가가 아닙니다. 이번 학습·개발과 작품/파일/픽셀이 분리되며 모델·정책·코드를 고정하고 모든 예측을 저장한 뒤 정답으로 채점했습니다. 추론 중 정답 마스크·카메라·깊이 접근을 차단했습니다.

‘정확 정렬’은 객체 영역을 224px 기준으로 환산한 대응점 평균 오차 ≤5px인 수용 결과, ‘잘못 수용’은 >10px인 수용 결과입니다. **부품 누락 검출률·제품번호 인식률·종이접기 오류 판정률이 아닙니다.**

| 자료 | 버전 | 영역 IoU | 정확 정렬 / 전체 | 잘못 수용 | 수용 | 보류 |
|---|---|---:|---:|---:|---:|---:|
'''+'\n'.join(tables)+'''

### 개선·악화 위치

'''+'\n'.join(notes)+'''

모든 작품별 결과를 아래에 공개합니다. 이 결과를 본 뒤 가중치·임계값을 다시 맞추지 않았습니다. v23/v24 모두 별도 실행 가능하도록 보존했고 앱 자동 교체는 하지 않았습니다.

새 검출기에서만 나온 영역이 최종 선택된 것은 전체 588장 중 1장이었고 정확 정렬을 추가하지 못했습니다. 추가된 오수용 2건은 모두 Bridge의 약 176~179° 반대 방향입니다. 이 두 사진은 영역 IoU가 소폭 좋아져도 방향은 틀렸습니다. 영역 분할을 잘하는 것과 방향/부품 관계를 정확히 이해하는 것은 다른 문제이며, 추가 학습 이득이 후속 단계에 거의 전달되지 않은 것이 이번 전체 성능 미개선의 관찰된 양상입니다.

| 작품 | 사진 수 | 정확 정렬 v23→v24 | 잘못 수용 v23→v24 | 영역 IoU v23→v24 |
|---|---:|---:|---:|---:|
'''+'\n'.join(perobject)+'''

## 자체 생성 이미지 시험

모델 고정 후, 평가 작품 중 정답 성적과 무관한 해시 순서로 8개 CAD를 골라 각 4조건, 총 **32장**을 만들었습니다. 새 시점·색 변화·절차적 배경을 적용했고 생성된 카메라/마스크 정답을 추론에서 차단했습니다. 학습에 넣지 않았습니다.

| 조건 | 버전 | 사진 수 | 수용 | 정확 5px | 잘못 수용 >10px | 보이는 영역 IoU |
|---|---|---:|---:|---:|---:|---:|
'''+'\n'.join(syntables)+'''

‘대상 없음’에서는 수용 결과 전부가 잘못된 수용입니다. ‘가림’은 외부 물체가 앞을 가린 것이며 부품을 제거한 누락 라벨이 아닙니다. 알려진 정상 CAD와 같은 렌더러 계열로 만든 통제 실험이므로 실사진보다 쉬울 수 있습니다. 이 결과로 실제 환경 일반화나 실제 누락 판정 완성을 주장하지 않습니다.

이미지 모음은 로컬 `research/alignment_v24/previews/synthetic-contact.jpg`, 생성기·분리 채점기는 `synthetic24.py`입니다. 원본 공개 사진을 합성 시험 이미지에 사용하지 않았습니다.

채점 후 별도 진단에서 복잡한 배경 8장 중 4장은 정확한 정렬 후보를 생성했지만 검증 점수 약 0.500~0.515가 고정 임계값 약 0.519에 못 미쳐 보류됐습니다. 나머지 4장은 정확한 후보 자체가 없었습니다. 이는 영역/국소 대응 실패와 최종 판단층의 분포 차이를 구분해야 함을 보여 줍니다. 점수는 검증된 확률이 아닙니다. 해당 8장의 정답에 맞춰 임계값을 낮추거나 재학습하지 않았습니다. 후속 개선은 학습 작품의 복잡한 배경·가림 조건에서 올바른 후보와 잘못된 후보를 함께 학습하고, 별도 개발 자료로 판단층을 검증하는 방식이어야 합니다.

## 실행·검증

프로젝트 루트에서 현재 CUDA 환경으로 실행합니다.

```powershell
.\\.venv-gpu\\Scripts\\python.exe research/alignment_v24/predict24.py <사진경로> --mesh <정상모델.ply>
```

정상 모델은 이진 little-endian 삼각형 PLY입니다. OMR을 자동 생성 AI로 취급하지 않습니다. 이 CLI는 이미 주어진 정상 모델과 사진을 비교하는 연구 도구이며 임의 제품을 알아서 선택하지 않습니다. 앱/APK 변경은 없습니다.

원래 실험 폴더에서 재학습/재채점을 덮어쓰기 하지 않도록 완료 파일이 있으면 중단합니다. 새 실험은 별도 폴더에서 분할·초기 체크포인트·프로토콜을 기록해야 합니다. 이번 순서는 `prepare_detector24 → train_detector24 → prepare_regions24 → train_regions24 → develop24 → freeze24 → evaluate24 → score24`입니다. `synthetic24.py generate/predict/score`는 고정 후 따로 실행합니다.

서버 회귀 시험 37개, 보류/형상/계승 제어 시험을 통과했습니다. 최종 체크포인트 변경, 이전 모델·ZIP 불변, 예측/마스크 해시, 개인정보 검사는 `results/verification.json`에 기록합니다. 공개용 ZIP은 `dist/alignment-v24-release.zip`, 분리 폴더 실행 재현은 `results/isolated-release-verification.json`에 기록합니다. 원래 연구 데이터 없이 가능한 것은 추론이며 전체 학습/과거 감사 재현에는 원래 공개 자료가 필요합니다.

## 남은 작업

- 실제 색/부품 ID가 없는 대칭 형상은 앞뒤가 시각적으로 구분되지 않을 수 있습니다. 색 포함 CAD·기준 부품·정상 사진 참조 또는 여러 시점 관측이 필요합니다.
- 현재 가장 큰 연결 요소 중심의 잘라내기는 분리된 작은 부품을 버릴 수 있습니다. 부품/대상별 마스크와 실제 가림 라벨로 검증할 후속 과제입니다.
- 렌더러가 메시 정점을 최대 160,000개로 균등 추출하고 점으로 투영합니다. 학습 CAD 정점 중앙값 50,302·최대 103,697과 달리 복잡한 평가 CAD는 중앙값 157,478·최대 2,352,890입니다. 복잡한 형상에서 작은 부품/표면을 성기게 만드는 원인 후보입니다. 삼각형 면 전체의 z-buffer 렌더링과 부품/면적 기반 표본화로 바꾸고, 같은 개발 시점에서 깊이·윤곽 보존을 검증한 뒤 국소 대응 학습을 다시 해야 합니다. 이번에는 렌더러를 바꾼 비교 실험을 하지 않았으므로 인과관계나 해결 완료를 주장하지 않습니다.
- 실제 부품 누락과 오접기 학습은 별개입니다. 정상→오류→수정 후 묶음, 오류 영역, 부품/접기선 방향, 단계 정보가 필요합니다. 기존 촬영표 형식을 유지합니다.
- 일반화 성능의 새 증거는 반복 평가가 아니라 새로운 출처·작품·촬영 회차를 봉인한 독립 평가로 확보해야 합니다.
- 학습/개발 구조물보다 훨씬 복잡한 제품의 사진·색 포함 정상 CAD·시점/영역 정답을 별도로 확보해야 합니다. 현재 평가용 18제품을 학습에 넣고 같은 성적을 비교하는 방법으로 해결해서는 안 됩니다.
- Android 3D·AR 실기기 검증은 기기 연결 후 진행해야 합니다.

## 개인정보

학습과 추론은 이 PC에서 수행했습니다. 개인정보·계정 제출·외부 학습·실험 추적·업로드는 없었습니다. 새 산출물의 경로는 프로젝트 상대 경로이고 공개용 묶음에서 원본 미디어·CAD·카메라 정답·캐시·로그·환경을 제외합니다. 알려진 로컬 식별자 검사를 통과한 파일만 포함합니다.
'''
 (R.parent/'docs/consolidation-v24.md').write_text(report,encoding='utf-8');print('v24 comparison report saved',flush=True)
if __name__=='__main__':main()
