from utils22 import *
def main():
 metrics=read(ROOT/'results/metrics.json')['methods'];verified=read(ROOT/'results/verification.json');rank=torch.load(ROOT/'results/ranker.pt',weights_only=True,map_location='cpu');ver=torch.load(ROOT/'results/verifier.pt',weights_only=True,map_location='cpu');train={n:read(ROOT/f'results/{n}-training.json') for n in ['ranker','verifier']};initial=read(ROOT/'results/ranker-initial.json');policy=read(ROOT/'results/frozen.json')['policy'];tables=[]
 for bench,title in [('legacy18','복잡한 제품18종 / 288장'),('new15','무작위 구조물15종 / 300장')]:
  lines=[f'### {title}','', '| 방법 | 선택 영역IoU | 수용 | 정확5px | 잘못 수용10px 초과 | 수용 중 정확률 | 전체 중 정확 수용률 |','|---|---:|---:|---:|---:|---:|---:|']
  for method in ['v20','v21','v21_whole_gate','v22']:
   a=metrics[method][bench]['all'];precision=f"{a['accepted_precision5']*100:.1f}%" if a['accepted'] else '—';lines.append(f"| {method} | {a['region_iou']:.3f} | {a['accepted']} | {a['object_precise5']} | {a['object_bad10']} | {precision} | {a['correct_accept_recall5']*100:.1f}% |")
  tables.append('\n'.join(lines))
 failure=read(ROOT/'results/failure-analysis.json')['summary'];diagnosis=failure['legacy18']
 perlines=['| 제품 | v21 정확5px | v22 정확5px | v21 잘못 수용>10px | v22 잘못 수용>10px | v21→v22 영역IoU |','|---|---:|---:|---:|---:|---:|']
 for seq,a in metrics['v22']['legacy18']['by_sequence'].items():
  b=metrics['v21']['legacy18']['by_sequence'][seq];perlines.append(f"| {seq.split('/')[-1]} | {b['object_precise5']} | {a['object_precise5']} | {b['object_bad10']} | {a['object_bad10']} | {b['region_iou']:.3f}→{a['region_iou']:.3f} |")
 text=f'''# 목표 모델에 맞춘 영역 선택·전체 형상 검증 v22

2026-11-29 KST. 실제 로컬 GPU 학습과 고정 후 비교 결과입니다. 알려진 정상 목표 메시와 RGB 사진을 받는 연구 모델이며, 제품 인식·실제 누락 판정·종이접기 오접기 승인·실기기 AR 검증을 완료했다는 뜻이 아닙니다. 모든 결과는 `can_advance=false`입니다.

**결론: 전체적인 개선에 실패했으며 v21 대체 모델로 채택하지 않습니다.** 복잡한 제품에서 잘못된 정렬을 받아들이는 경우는 크게 줄었지만 정확한 정렬도54건에서15건으로 줄었고, 선택 영역IoU는0.475에서0.131로 악화됐습니다. 학습을 실제 수행했다는 사실과 성능 개선 여부를 구분합니다. 아래 결과와 실패 원인을 보존하며, 시험 결과를 보고 임계값이나 가중치를 다시 바꾸지 않았습니다.

## 실패 구조와 변경

v21 검출기는 사진에서 레고처럼 보이는 큰 영역을 고를 뿐 **어떤 정상 3D 모델을 찾는지 입력받지 않았습니다.** 주변 물체를 선택하면 뒤의 대응도 잘못된 영역에서 시작합니다. 또한 수용 조건은 8개 이상 inlier, 잔차, 일부 영역 분포 등이어서 몇 군데만 맞아도 전체 3D 형상이 어긋난 자세를 통과시킬 수 있었습니다. 이전의 복잡한 제품288장에서는283건을 수용했지만, 검출 영역 기준10px를 넘는 오정렬182건이 포함됐습니다.

v22는 두 단계를 바꿨습니다.

1. **목표를 조건으로 영역 선택:** [공식 SAM](https://github.com/facebookresearch/segment-anything)의 고정 ViT-B와 기존 검출기로 최대48개 영역 후보를 생성합니다. 각 후보를 정상 3D 모델의288개 렌더와 비교하는 ResNet을 GPU로 학습했습니다. 학습 배치의 다른 객체를 부정 예시로 사용해 특정 목표를 구분합니다. SAM 자체를 새로 학습한 것은 아닙니다. [CNOS](https://github.com/nv-nguyen/cnos)의 후보/템플릿 비교 접근을 참고했으며 DINOv2나 CNOS 재현을 주장하지 않습니다.
2. **전체 형상 검증:** 기존 v21 후보에 목표 모델과 비슷한 영역2개의 자세 후보를 추가합니다. 각 자세에서 정상 메시 전체를 다시 투영하고, 전체 투영 범위를 담는 새 창으로 사진과 렌더를 비교합니다. 별도의 시각 신경망이 표면 위치별 일치를 학습하며 평균과 낮은25% 구역의 점수를 함께 씁니다. 일부 점의 높은 일치만으로 통과하지 않도록 했습니다. 원본 사진 안에 들어오는 메시 비율과 양의 깊이도 확인합니다.

정확한 투영과 다른 목표를 대입한 경우, 사진 밖으로 벗어난 경우를 학습 자료에서 대조 검사했습니다. 점수 집계의 통제 실험에서25%만 일치하는 지도는 낮은 점수, 전체가 일치하는 지도는 높은 점수를 냈습니다. 이것은 신경망의 실제 사진 정확도와 별개의 구현 검사입니다.

## 자료와 학습

[MobileBrick 공식 자료](https://github.com/ActiveVisionLab/MobileBrick)에서 **실사진869장(학습789·개발80)**과 대응 마스크/카메라를 추가 확보했습니다. 총3,476파일,1,395,410,256바이트입니다. 기존 촬영 회차의 미사용 프레임이므로 새로운 독립 객체/출처나 실제 오류 사진으로 세지 않습니다. 기존100개 학습 객체·20개 개발 객체 구분을 유지했고, 전체 사용 사진은 학습3,429장·개발480장입니다. 파일/픽셀 해시 및 객체의 학습·개발·시험 중복은0입니다.

- **목표 비교 모델:** {train['ranker']['parameters']:,}파라미터,16epoch, GPU 학습/개발 평가 {train['ranker']['seconds']/60:.1f}분. 선택 epoch{rank['epoch']}, 변경 텐서{len(rank['changed_tensors'])}개. 개발의20객체 검색 지표는 {initial['target_top1']*100:.2f}%→{rank['development']['target_top1']*100:.2f}%입니다. 준비된 객체 crop과 렌더 갤러리를 쓰는 중간 지표이며, 실제 장면의 탐지 정확도와 다릅니다.
- **전체 형상 검증 모델:** {train['verifier']['parameters']:,}파라미터,16epoch, GPU 학습/개발 평가 {train['verifier']['seconds']/60:.1f}분. 선택 epoch{ver['epoch']}, 변경 텐서{len(ver['changed_tensors'])}개. 특징 추출부도 실제 변경했습니다.
- **검증 학습 쌍:** 학습7,199·개발960쌍. 기존 학습/개발 실사진에서 정확한 자세, 크기/위치/회전이 틀린 자세, 다른 객체의 메시를 대입한 경우를 만들었습니다. **생성한 정렬 오류 정답이며 실제 촬영한 조립 누락/오접기 라벨이 아닙니다.** 다른 객체를 짝지은 부정 예시는 같은 split 안에서만 만들었습니다. 여러 물체를 붙인 합성 장면을 학습했다고 주장하지 않습니다.
- 장치: {train['ranker']['gpu']}. 두 학습 루프 합계 {(train['ranker']['seconds']+train['verifier']['seconds'])/60:.1f}분은 다운로드·자료 준비·전체 평가 시간을 제외합니다. 사전학습 SAM은 고정이고, 프로젝트의 비교/검증 CNN만 미세조정했습니다. 단일 초기값 실험입니다.

정렬을 잘못 수용하는 손실을 더 크게 두고 개발160장(20객체에서 기존4+추가4장씩)에서 기준을 정했습니다. 검증용 생성 부정 예시의95백분위 이상만 후보 임계값으로 허용했습니다. 선택 기준은 `정확5px 수용 수 -4×오류10px 초과 수용 수 -중간 오차 수용 수`이며 최종 threshold={policy['threshold']:.6f}, 원본 화면 내 메시 비율≥{policy['min_frame']:.2f}입니다. 이 값은 확률 보장이 아니며 시험 결과로 재조정하지 않았습니다.

## v20·v21 비교

**기존에 여러 번 평가한 동일588장**입니다. 새 독립 평가라고 부르지 않습니다. 모델·정책·소스·의존성을 고정한 뒤588장 전체 예측을 저장했고, 그 뒤 GT를 열었습니다. 추론에는 RGB와 정상 메시만 사용합니다. 시험 GT mask/pose/intrinsic/depth 파일 접근 차단 기록은0건입니다. 초점거리는 기존 학습 자료 중앙값이며 실제 시험 카메라 정답을 넣지 않았습니다.

{(chr(10)*2).join(tables)}

위 표의 정확5px/오류10px는 **실제 객체 bbox 긴 변을224px로 정규화한 메시 정점 평균 투영 오차**입니다. 5~10px 사이는 두 열 어디에도 포함하지 않습니다. 이2D 투영 지표만으로 대칭·가림을 모두 고려한 정확한6D 자세나 실기기 AR 정확도를 입증하지 않습니다. v20은 정밀 자세 출력이0건이므로 수용 중 정확률은 계산할 수 없어 —로 표시합니다. 정확 수용 수0은 승인할 수 있는 정렬 결과가 없다는 뜻입니다. 목표가 사진에 있는 정상 장면의 정렬 평가이며, 실제 결함의 오경보/recall은 아닙니다.

이전 v21 보고서의182건과 같은 **검출 영역224px 기준**으로 비교한 복잡한 제품의10px 초과 수용은 v21 {metrics['v21']['legacy18']['all']['crop_bad10']}건→v22 {metrics['v22']['legacy18']['all']['crop_bad10']}건입니다. 실제 객체 기준과 검출 영역 기준을 섞어서 성능 향상으로 주장하지 않습니다.

`v21_whole_gate`는 원래 v21 영역/자세 후보만 두고 새 전체 형상 검증으로 다시 순위를 정하고 거부한 대조군입니다. 전체 v22와의 차이는 목표를 조건으로 한 영역 후보 추가의 효과를 보여줍니다. 영역IoU는 **실제로 선택한 후보 마스크** 기준입니다. v20/v21도 사용했던 최대 연결 성분을 대상으로 다시 계산했으므로 과거 모든 전경 픽셀 IoU와 정의가 다릅니다.

거부한 사진의 방향값은 참고용 v21 결과로 돌아갑니다. 따라서 전체 시점30° 이내 수와 수용한 정확한 자세 수를 혼동하면 안 됩니다. 상세 JSON에는 두 지표를 분리했습니다. 전체588장에 대한 정확 수용률도 같이 보여주므로 전부 거부해서 정확해 보이게 만들지 않습니다.

{chr(10).join(perlines)}

객체 단위 paired bootstrap95% 구간은 `results/verification.json`에 있습니다. 기존 시험을 반복 사용한 적응 편향, 사전학습 SAM의 공개 데이터 중복 가능성까지 제거해 주는 검증은 아닙니다. SAM의 원래 대규모 학습 자료와 이 벤치마크의 중복 여부는 독립적으로 확인하지 못했습니다.

## 점수 산출 후 실패 원인 분석

이 절은 고정된588장 예측을 채점한 뒤 수행한 진단입니다. 시험 정답으로 후보의 품질을 측정했지만, 이 결과를 학습·체크포인트 선택·수용 기준 변경에 사용하지 않았습니다. 해당 후보의 정답IoU를 알고 고르는 oracle 수치는 배포 가능한 성능이 아닙니다.

- **영역 후보 생성만의 문제가 아닙니다.** 복잡한 제품288장 중 {diagnosis['oracle_iou_half_count']}장에는 실제 객체와IoU≥0.5인 후보가 있었습니다. 그러나 목표 비교 모델의1위가IoU≥0.5인 사진은 {diagnosis['ranked_iou_half_count']}장뿐이었고, 좋은 후보가 있는데도 놓친 사진이 {diagnosis['oracle_exists_but_ranked_below_half']}장이었습니다. 정답으로 최적 후보를 고를 때 평균IoU는 {diagnosis['oracle_candidate_iou_mean']:.3f}입니다. 나머지81장은 후보 생성 자체도 개선해야 합니다.
- **부분 물체/배경에 대한 학습이 부족했습니다.** 1위 후보 면적/실제 객체 면적의 중앙값은 {diagnosis['median_ranked_area_vs_gt']:.3f}입니다. 실제 미리보기에서 자동차의 작은 부품이나 배경 무늬를 선택한 사례를 확인했습니다. 학습은 객체 전체 crop과 다른 객체를 구별하도록 구성했으며, SAM이 만든 작은 부품·잘린 객체·배경 후보를 직접 부정 예시로 학습시키지 않았습니다. 모든 crop을224px로 확대하는 처리도 작은 부분을 전체와 혼동하게 할 수 있습니다. 이는 코드와 관찰에 근거한 원인 가설이며 요인별 인과 효과를 따로 입증한 실험은 아닙니다. 준비된 개발 crop 검색87.1%를 실제 탐지 성공으로 해석하면 안 됩니다.
- **전체 형상 검증은 복잡한 정상 제품도 과하게 거부했습니다.** 기존 v21의 정확한54건에 해당하는 후보 점수 중앙값은 {diagnosis['v21_good5_score_median']:.3f}로 개발에서 고정한0.8보다 낮았습니다. 그중 {diagnosis['v21_good5_score_below_frozen_gate']}건이 기준 미달이었습니다. 대체 후보까지 포함한 최종 결과에서는 기존 정확54건 중41건이 거부됐고,1건은 부정확해졌으며, 기존에 정확하지 않았던3건이 새로 정확해졌습니다. 단순 구조물의 정확 후보 점수 중앙값 {failure['new15']['v21_good5_score_median']:.3f}와 큰 차이가 납니다. 학습한 작은 구조물·생성 자세 오류와 복잡한 제품 실사진 사이의 차이가 주요 원인으로 의심됩니다.
- **영역 선택 추가의 이득은 제한적이었습니다.** 원래 후보에 새 전체 검증만 적용한 대조군은 복잡한 제품에서 정확13건/잘못 수용4건, 전체v22는 정확15건/잘못 수용4건입니다. 전체 검증의 거부 효과와 영역 선택의 개선을 분리해 봐야 합니다. 반복·대칭 구조에서는 전체 투영 범위 검사도 잘못된 자세를 모두 막지 못했습니다.

다음 실험은 기존 시험 장면을 학습에 넣거나0.8을 낮춰 맞추는 방식으로 진행하면 안 됩니다. **학습 객체에서 실제 추론과 같은 후보를 먼저 생성하고**, (1)전체 목표 후보, (2)목표의 일부만 담은 후보, (3)다른 객체, (4)배경으로 나눠 순위 학습을 해야 합니다. 개발 객체에서도 같은 후보 생성 절차로 end-to-end 영역IoU와 정확 수용률을 함께 선택 기준에 넣어야 합니다. 후보 파일은 `image_id, object_id, capture_session_id, split, target_mesh, proposal_mask, target_coverage, proposal_purity, proposal_area_fraction, label_source`를 갖고, 분할은 객체/촬영 회차 단위로 고정합니다. 부분 후보는 coverage와purity를 따로 저장해야 작은 정확 부품을 전체 대상의 정답으로 취급하지 않습니다.

전체 검증에는 학습 전용 복잡한 제품의 정상 사진/메시/카메라와 실제 matcher가 낸 좋은·나쁜 자세를 추가해야 합니다. 가림·카메라 오차·대칭으로 정렬이 불확실한 경우는 별도 보류 대상으로 평가합니다. 다음 비교에는 기존588장과 출처/객체/촬영 회차가 분리된 새 자료가 필요합니다. 이번 추가869장은 같은 기존 촬영 회차여서 이 요구를 충족하지 않습니다. 실제 누락·오접기 자료와 정상 상태 비교는 여전히 별도이며, 이번 학습만으로 임의 작품의 조립 오류를 판정할 수 없습니다.

## 실행과 남은 작업

프로젝트 루트에서 다음처럼 실행합니다.

```powershell
.venv-gpu/Scripts/python.exe research/alignment_v22/predict22.py <사진> --mesh <정상_메시.ply>
```

CUDA PyTorch 환경과 binary little-endian 삼각형 PLY가 필요합니다. 추론은 로컬에서만 실행하며 외부 다운로드/업로드를 하지 않습니다. SAM의 공개 가중치와 v20/v21의 고정 모델, v22의 두 학습 모델을 사용합니다. 캐시는 v22/cache 안에만 생성합니다. LDraw OMR은 별도로 제공/변환해야 하는 정상 모델 자료이며 AI 자동 생성으로 취급하지 않았습니다.

출력 translation은 메시 중심을0, bbox 지름을1로 만든 정규화 좌표입니다. 원래 메시 좌표계의 카메라 위치를 복원할 때는 `camera_position = center + diameter * (-R.T @ translation)`을 사용해야 합니다. Unity/ARCore 좌표계 변환과 실제 카메라 보정은 별도이며 이 값을 Unity 월드 좌표로 바로 넣으면 안 됩니다.

재현 순서: `acquire22 → prepare22 + prepare_verifier22 → audit22 → train_verifier22 → train_rank22 → development22 → lock_dependencies22 → evaluate22 → score22 → verify22`. 기존 v19~v21 공개 원본/모델/메타데이터가 필요합니다. 기존 결과·잠금을 삭제하고 시험에 맞춰 재학습하지 말고 새 실험은 별도 버전에서 수행해야 합니다.

남은 검증은 다음과 같습니다.

- 학습에 없던 복잡한 제품·다중 물체 장면·외부 가림의 새 실제 사진과 CAD 대응을 별도 확보하고 객체/촬영 회차 단위로 나눌 것. 이번 추가 프레임만으로 촬영 환경의 다양성까지 크게 늘었다고 주장할 수 없습니다.
- 정렬 수용 기준의 새로운 출처/기기 일반화와 정확 수용률을 함께 확인할 것. 실제 카메라 intrinsics를 ARCore로 받으면 근사 초점거리의 한계를 줄일 수 있으나 이번에는 기기 연결/AR 검증을 하지 않았습니다.
- 실제 누락/오접기에서 정상 부위는 정렬하되 결함 부위를 과하게 수정해서 숨기지 않는지 별도 검증할 것. 전체 형상 불일치는 정렬 실패, 가림, 실제 누락을 아직 구별하지 않습니다. 이 검증 점수를 조립 오류 판정으로 바로 사용하면 안 됩니다.
- 종이접기 접기 동작과 실제 오접기 라벨은 별도 작업입니다. 이번 레고 정렬 학습으로 종이접기 오류 성능이 개선됐다고 주장하지 않습니다.

자동 승인 API·앱 모델·실기기 AR은 승격하지 않았습니다. 시연 작품을 임의로 정하지 않았습니다.

## 개인정보·산출물

개인 사진·이름·이메일·계정을 학습에 쓰거나 업로드하지 않았습니다. 공식 공개 자료를 익명 수신했으며 학습/추론/추적은 이 PC 안에서 진행했습니다. 관련 없는 PC 파일은 수정하지 않았습니다. 알려진 사용자 식별자·사용자 경로·체크포인트 메타데이터 검사 결과 {verified['known_local_identifier_matches']}건입니다. 공개 원본 사진/마스크/카메라/깊이/메시, 캐시, 로그, 환경은 공유 보관 파일에서 제외합니다. 이 검사는 알려진 식별자 검사이며 모든 임의 개인정보의 완전 탐지를 보장하는 것은 아닙니다.

주요 기록: `source/research-review.json`, `results/data-audit.json`, 두 학습 history, `development-selection.json`, `frozen.json`, `test-predictions.json`, `metrics.json`, `failure-analysis.json`, `verification.json`. 공개 SAM 소스/가중치의 출처와 Apache2 고지를 보존합니다. 원자료의 재배포 권한이나 모든 가중치의 무제한 상업 이용을 새로 부여한다는 뜻이 아닙니다.
'''
 p=R.parent/'docs/target-whole-shape-v22.md';p.write_text(text,encoding='utf-8');readme=R.parent/'README.md';s=readme.read_text(encoding='utf-8');a=metrics['v22']['legacy18']['all'];b=metrics['v21']['legacy18']['all'];entry=f"- [목표 3D 모델 영역 선택·전체 형상 GPU 검증 v22](docs/target-whole-shape-v22.md): 공개 실사진869장 추가, 두 CNN 각각16epoch 학습. 복잡한 제품 반복 평가에서 실제 객체 기준 정확5px 정렬 {b['object_precise5']}→{a['object_precise5']}건, 잘못 수용>10px {b['object_bad10']}→{a['object_bad10']}건, 영역IoU {b['region_iou']:.3f}→{a['region_iou']:.3f}. 전체 개선 실패로 v21 대체에 미채택. 후보 선택 실패와 정상 과다 거부 원인을 기록했으며 시험 재조정·자동 승인은 없습니다.\n";s='\n'.join(line for line in s.split('\n') if not line.startswith('- [목표 3D 모델 영역 선택·전체 형상 GPU 검증 v22]'));readme.write_text(s.replace('## 먼저 볼 문서\n','## 먼저 볼 문서\n\n'+entry,1),encoding='utf-8');print('Report and README updated',flush=True)
if __name__=='__main__':main()
