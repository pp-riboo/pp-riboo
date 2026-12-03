from utils21 import *
def main():
 metrics=read(ROOT/'results/metrics.json')['methods'];train=read(ROOT/'results/training-complete.json');ck=torch.load(ROOT/'results/local.pt',weights_only=True,map_location='cpu');initial=read(ROOT/'results/initial-local-metrics.json');verified=read(ROOT/'results/verification.json');diag=read(ROOT/'results/development-sift-diagnosis.json')['summary'];policy=read(ROOT/'results/frozen.json')['policy'];secondary=read(ROOT/'results/post-score-diagnosis.json')['summary'];tables=[]
 for bench,label in [('new15','반복 평가: 무작위 레고 15종 / 300장'),('legacy18','반복 평가: 복잡한 실제 제품 18종 / 288장')]:
  lines=[f'### {label}','', '| 방법 | 시점 30° 이내 | 평균 시점 오차 | 수용한 정렬 | 실제 투영 오차 ≤5px | ≤10px |','|---|---:|---:|---:|---:|---:|']
  for v in ['v19','v20','v21']:
   a=metrics[v][bench]['all'];lines.append(f"| {v} | {a['view_within30']}/{a['count']} | {a['view_mean_deg']:.2f}° | {a['pose_accepted']} | {a['precise5']} | {a['precise10']} |")
  tables.append('\n'.join(lines))
 detail=['| 제품 | v19 30° 이내 | v20 30° 이내 | v21 30° 이내 | v21 정밀 5px | v21 수용 |','|---|---:|---:|---:|---:|---:|']
 for s,a in metrics['v21']['legacy18']['by_sequence'].items():detail.append(f"| {s.split('/')[-1]} | {metrics['v19']['legacy18']['by_sequence'][s]['view_within30']} | {metrics['v20']['legacy18']['by_sequence'][s]['view_within30']} | {a['view_within30']} | {a['precise5']} | {a['pose_accepted']} |")
 text=f'''# 사진·렌더 국소 대응과 3D 자세 학습 v21

기록일: 2026-11-29 KST. 실제 로컬 GPU 학습 및 고정된 모델 평가 결과입니다. 정상 목표 메시가 주어진 연구 조건이며, 임의 제품 인식·실제 누락 판정·종이접기 오접기 판정의 완성이 아닙니다. 모든 출력은 `can_advance=false`입니다.

## 무엇이 실패했고 무엇을 바꿨는가

v20은 ResNet의 전역/3×3 특징으로 렌더 한 장을 고르는 학습이었습니다. 최종 정렬은 학습하지 않은 기존 SIFT와 2D affine에 의존했습니다. 반복되는 돌기, 색상 사진과 무채색 렌더의 차이, 원근/가림 변화에 대한 국소 대응 감독이 없었습니다. 개발 자료의 통제 실험에서 가까운 렌더 80쌍, **정답 카메라로 렌더한 80쌍 모두 기존 정렬 성공 0건**이었습니다. 대응점 중앙값은 각각 {diag['near']['original_matches_median']}, {diag['exact']['original_matches_median']}개. 흑백+마스크 SIFT로 바꿔도 중앙값 {diag['near']['gray_ratio_matches_median']}, {diag['exact']['gray_ratio_matches_median']}개였습니다. 따라서 시점만 잘 고르는 것으로 해결할 수 없음을 확인했습니다. 이 통제 실험은 개발 자료에만 수행했습니다.

v21은 다음을 구현했습니다.

1. 공개 깊이+카메라+정상 메시로 사진 픽셀↔3D 표면↔렌더 픽셀 대응 정답을 생성. 깊이/정상 메시 기준 양쪽에서 보이는 표면만 선택하고 가까운 점을 부정 예시로 밀어내지 않도록 8px 제외 구간을 적용했습니다.
2. ImageNet 초기 ResNet18의 세 단계 특징을 합쳐 56×56×64 국소 특징을 학습. RGB 변동, 렌더의 평면 회전·이동·크기 변화를 추가하고 쌍방향 대비 손실을 사용했습니다.
3. v20 후보 16개와 학습한 국소 특징 후보 8개를 합쳐 상호 대응점을 검증. 2D affine 대신 2D↔3D PnP RANSAC 및 LM으로 자세를 추정합니다.
4. 배경 마스크 바깥 패딩을 0으로 수정하고 렌더 밝기 잡음을 median3으로 줄였습니다. 3D 좌표 정답은 영상 보간으로 만들지 않았습니다. 렌더러는 가시 정점을 사용하는 근사 방식이며 삼각형 단위의 정확한 래스터라이저는 아닙니다.
5. 개발 자료에서 정렬 수용 정책을 선택한 뒤 코드·가중치·카메라 가정·설정을 해시로 고정했습니다. 정렬을 보류하면 v20 시점으로 돌아가며 자동 승인하지 않습니다.

정답 대응점을 넣는 좌표계 대조 실험은 통과했습니다. 정렬의 내부 inlier 수를 실제 정확도로 부르지 않고, 평가 정답으로 계산한 투영 오차를 별도로 기록했습니다.

## 추가 공개 자료와 실제 GPU 학습

[MobileBrick 공식 자료](https://code.active.vision/MobileBrick/)에서 기존 학습·개발 사진에 해당하는 **새 깊이 파일 3,040개, 167,846,792바이트**를 익명 다운로드했습니다. 새 사진 3,040장을 확보했다는 뜻이 아닙니다. 기존 100개 학습 객체/2,640장, 20개 개발 객체/400장에 새로운 국소 대응 감독을 추가했습니다. 기존 객체 구분을 유지했고 시험 객체와 중복은 0개입니다.

학습 5,280쌍·개발 800쌍(각 사진의 근접 시점/정답 시점 렌더), 쌍당 256개 가시 대응점을 준비했습니다. 정답 시점 렌더는 학습과 개발 통제 실험에서만 사용하며 시험 추론에는 쓰지 않았습니다. 최근접 정점과 실제 깊이의 차이가 메시 지름의 2.5% 이하인 점을 쓰는 근사 라벨이므로 작은 부품에는 오차가 남습니다. 이 깊이는 정상 형상에서 투영한 정답이며, 실제 사진의 손 같은 외부 가림이나 실제 누락까지 반영한다고 가정할 수 없습니다.

- 장치: {train['device']}, CUDA PyTorch. 외부 학습/실험 추적/업로드 없음.
- 학습 가능 파라미터: {train['trainable_parameters']:,}; 실제 24 epoch, 학습·개발 평가 루프 {train['seconds']/60:.1f}분. 다운로드/쌍 준비/최종 평가 시간 제외.
- 선택 epoch: {ck['epoch']}; 변경된 텐서 {verified['changed_tensors']}개 중 특징 추출부 {verified['changed_non_head_tensors']}개. 판정 임계값만 바꾼 것이 아닙니다.
- 개발 근접 시점 PCK@8px: {initial['near']['pck8']*100:.2f}% → {ck['development']['near']['pck8']*100:.2f}%; PCK@5px: {initial['near']['pck5']*100:.2f}% → {ck['development']['near']['pck5']*100:.2f}%.
- 개발 정답 시점 PCK@8px: {initial['exact']['pck8']*100:.2f}% → {ck['development']['exact']['pck8']*100:.2f}%.
- 이는 주어진 참조 영상 안의 대응점 지표입니다. 실제 제품 전체의 누락 정확도나 정렬 성공률로 해석하면 안 됩니다. 초기 비교는 같은 구조의 ImageNet 초기 특징+미학습 투영층이며 v19/v20 자체의 PCK 비교가 아닙니다.
- 단일 초기값 실험입니다. 여러 초기값에서 재현되는지는 아직 검증하지 않았습니다.

[GigaPose](https://github.com/nv-nguyen/gigapose), [PicoPose](https://github.com/foollh/PicoPose)의 국소 대응 접근을 참고했지만 해당 모델 재현/가중치 사용을 주장하지 않습니다. GigaPose의 2TB 이상 전체 합성 자료는 내려받지 않았습니다. [PCAD](https://github.com/tmdt-buw/pcad-dataset)는 산업 조립 사진/CAD 후보로 조사했으나 이번 실행에서는 접근·이용 조건 확인과 확보를 완료하지 못해 학습했다고 세지 않았습니다. PIXIE는 시험용이므로 학습에서 제외했습니다. OMR을 자동 3D 생성으로 취급하지 않았습니다.

## 고정 후 v19·v20 비교

**두 평가 묶음 모두 이미 이전 버전에서 사용한 반복 벤치마크**입니다. 새로운 독립 시험, 모든 레고에 대한 일반화 보장이 아닙니다. 새 모델·정책 선택에는 개발 자료만 사용했습니다. 평가 RGB와 공급된 정상 메시만 추론에 쓰며 GT mask/pose/intrinsic/depth 파일 접근 차단을 적용했습니다. 모든 588장 예측을 저장하고 해시를 고정한 뒤 평가 정답을 열었습니다.

{chr(10).join(tables)}

v19/v20은 기존 SIFT 수용이 모두 0건이며 3D 자세를 출력하지 않았습니다. 위 정밀 열의 0은 '사용 가능한 정밀 정렬 결과가 없음'을 뜻하며, 존재하지 않는 3D 자세 오차를 계산했다는 뜻이 아닙니다. v21의 정밀 기준은 최대 2,000개 메시 정점의 정답/예측 투영 차이 평균이 **검출 영역 224px 좌표에서 5px 이하**입니다. 대칭 등가 자세를 허용하지 않으며, 표면 가림을 완전히 고려한 BOP VSD 지표도 아닙니다. 수용 건수와 정확한 정렬 건수를 분리해서 봐야 합니다. 모든 자세는 시험 카메라 정보 없이 **학습 자료에서 구한 초점거리 중앙값**을 사용한 근사치입니다.

보조 검사로 실제 객체 bbox 크기에 맞춰 224px로 정규화한 투영 오차도 확인했습니다. 이 기준의 5px 이하 정렬은 무작위 15종 **{secondary['new15']['object_normalized_precise5']}/300장**, 복잡한 18제품 **{secondary['legacy18']['object_normalized_precise5']}/288장**입니다. 계산법은 시험 예측 진행 중 정답을 열기 전에 `source/secondary-metric-plan.json`과 잠금 파일에 기록했으며 모델 선택에는 사용하지 않았습니다. 넓은 배경을 포함한 검출 영역 때문에 정밀도가 좋아 보이는 착시를 줄이는 보조 지표입니다. 수용했으나 원래 검출 영역 기준으로도 10px를 넘는 경우는 각각 {secondary['new15']['accepted_but_gt_reprojection_over10']}장, {secondary['legacy18']['accepted_but_gt_reprojection_over10']}장입니다. 따라서 수용 여부를 앱의 정답 승인으로 쓰면 안 됩니다.

선택된 정책: score_floor={policy['score_floor']}, v20 대비 방향 변화 상한={policy['max_deviation_deg']}°. 개발 목적식은 `시점30도 건수 + 0.5×정밀5px 건수 - 0.3×(수용-정밀10px 건수)`였습니다. 시험 결과를 보고 이 값을 고치지 않았습니다.

{chr(10).join(detail)}

객체 단위 paired bootstrap 95% 구간은 `research/alignment_v21/results/verification.json`에 있습니다. 반복 벤치마크의 적응 편향까지 제거하는 신뢰구간은 아닙니다. 영역 검출기는 v20 그대로이며, 실제 조립 오류 라벨이 없는 이 자료로 누락 recall/정상 오경보 개선을 주장하지 않습니다.

## v21에서 남은 실패 원인

시험을 채점한 뒤 각 제품의 첫 평가 사진을 빠짐없이 시각화했습니다. 성공한 사진만 고른 예시는 아닙니다. Cabin은 16장 모두 검출 영역 기준 정밀5px를 만족했지만 Colosseum은 시점30° 및 정밀 정렬 모두 0건입니다. Jeep의 시점30° 이내는 v20 5장→v21 3장으로 감소했습니다. 모든 제품이 좋아졌다고 주장할 수 없습니다.

Audi의 첫 예시에서는 목표보다 주변 병/선반을 중심으로 잘랐고, Colosseum은 옆의 자동차 영역을 크게 포함했습니다. 현재 검출기는 **입력한 정상 메시가 어떤 객체인지 조건으로 받지 않는** v20 모델이라 여러 물체 중 목표를 고르는 문제가 남아 있습니다. Boat 예시에서는 국소 대응의 RANSAC 조건을 통과해도 전체 투영 형상이 사진 밖으로 크게 벗어났습니다. 현재 수용 규칙은 대응점의 잔차·개수·일부 영역 분포를 검사하며, 전체 정상 메시의 가시 면적·윤곽 일치·다른 후보 대비 불확실성을 충분히 검증하지 못합니다. 이는 사후 설명이며, 해당 시험 정답으로 임계값을 고치지 않았습니다.

따라서 다음 학습은 정상 모델을 조건으로 한 목표 영역 검출, 학습 객체끼리의 방해물/반복 돌기 부정 예시, 전체 형상 투영을 이용한 정렬 거부 학습이 우선입니다. 새 복잡 제품/다중 물체 개발 자료에서 먼저 검증하고 별도의 새로운 평가 자료를 확보해야 합니다. 같은 18개 시험 제품의 정답에 맞춰 거부 임계값만 높이는 방식으로 해결했다고 주장하지 않습니다.

## 실행과 남은 작업

프로젝트 루트에서:

```powershell
.venv-gpu/Scripts/python.exe research/alignment_v21/predict21.py <사진> --mesh <정상_메시.ply>
```

CUDA와 기존 프로젝트 의존성이 필요합니다. 메시는 삼각형 면을 가진 binary little-endian PLY여야 합니다. 알려진 정상 목표 메시와 사진을 입력하는 연구 CLI이며, 제품 검색·LDraw 원본 변환·실제 오류 승인 API가 아닙니다. 추론 시 외부 통신하지 않으며 `alignment_v21/cache/cli-templates`에 로컬 렌더만 생성합니다. `results/local.pt`, v20 검출/시점 가중치 및 `results/frozen.json`을 사용합니다. 기존 결과를 보존하기 위해 같은 학습/평가 명령의 재실행은 잠금으로 막습니다. 새 실험은 별도 버전에서 수행해야 합니다.

재현 순서: `acquire21.py → prepare21.py → diagnose21.py → train21.py → development21.py → evaluate21.py → score21.py → verify21.py`. 최초 실행에서는 준비 중 발견한 점 렌더 잡음을 줄이기 위해 `smooth_cache21.py` 마이그레이션을 한 번 실행했습니다. **현재 prepare21은 이미 같은 필터를 포함하므로 새 준비 뒤 이 마이그레이션을 중복 실행하면 안 됩니다.** 전체 재현은 기존 v19/v20 공개 원본과 해시 목록이 필요합니다.

다음에 필요한 자료/개선은 다음과 같습니다.

- 학습되지 않은 복잡한 완성 제품의 실사진+정상 CAD+카메라 자세 대응. 현재 학습은 무작위 레고 구조물이 중심이라 실제 제품의 복잡한 질감·가림까지 충분히 대표하지 못합니다. 새 출처는 사용 조건 확인과 객체 단위 분리부터 수행해야 합니다.
- 카메라의 실제 intrinsics: 앱에서는 ARCore/카메라 API의 초점거리·주점을 활용할 수 있습니다. 이번 비교에서는 시험 정답으로 제공하지 않았으므로 근사 초점거리 오차가 남습니다.
- 가림을 정확히 판정하는 삼각형/depth 렌더러, 1px 단위 대응 보정, 반복 돌기·대칭을 처리하는 표면별 불확실성. 낮은 개발 오차가 새 제품의 정렬 정확도를 보장하지 않습니다.
- 시연 작품 선정 후 정상/누락/수정 후 실사진을 동일 자세에 한정하지 않고 촬영. 최소 3개 별도 촬영 회차, 6방향×3높이, 배경·조명 2종 이상으로 시작하고 회차 전체를 학습/개발/최종 평가로 분리합니다. 누락 부품 ID, 가림 정도, 오류 마스크, 정상 대응 사진, 수정 후 검증 사진을 기록해야 실제 누락·교정 성능을 측정할 수 있습니다.
- 종이접기는 별도 제작한 단계별 표면/접기 동작과 실제 오접기 라벨이 필요합니다. 이번 레고 정렬 학습이 종이접기 오류 성능까지 개선했다고 주장하지 않습니다.

README 및 검증 기록을 갱신했으며 앱 자동 승인·AR 정밀 배치는 승격하지 않았습니다. 실기기 검증도 이번 실행에서 하지 않았습니다.

## 개인정보와 산출물

개인 사진·계정·이름·이메일을 학습 자료로 사용하지 않았습니다. 프로젝트 외 파일은 수정하지 않았습니다. 다운로드는 공식 공개 자료의 익명 수신만 사용했습니다. 업로드·원격 GPU·실험 추적 서비스를 사용하지 않았습니다. 기록/체크포인트 메타데이터에서 알려진 로컬 사용자 식별자 및 사용자 경로 검사 결과 {verified['known_local_identifier_matches']}건입니다. 이는 알려진 식별자 검사이며 임의 개인정보를 완벽하게 탐지한다는 보장은 아닙니다. 원본 사진/깊이/메시/렌더/환경/캐시/로그는 배포 대상에서 제외합니다.

핵심 기록: `results/training-history.json`, `development-sift-diagnosis.json`, `development-selection.json`, `frozen.json`, `test-predictions.json`, `metrics.json`, `verification.json`, `source/public-source-review.json`.
'''
 p=R.parent/'docs/local-correspondence-v21.md';p.write_text(text,encoding='utf-8');readme=R.parent/'README.md';s=readme.read_text(encoding='utf-8');a=metrics['v21']['legacy18']['all'];entry=f"- [사진·렌더 국소 대응 GPU 학습 v21](docs/local-correspondence-v21.md): 공개 깊이 3,040개를 추가해 국소 특징 24 epoch 학습. 복잡한 제품 반복 평가에서 시점 30° 이내 v19 50·v20 42→v21 {a['view_within30']}/288장, 정밀 5px 정렬 {a['precise5']}건/수용 {a['pose_accepted']}건. 수용과 정확도를 구분하고 시험 재조정 없이 비교했습니다. 실제 누락 판정·종이접기·자동 승인 완성이 아니며 실행 방법과 남은 작업을 기록했습니다.\n"
 s='\n'.join(line for line in s.split('\n') if not line.startswith('- [사진·렌더 국소 대응 GPU 학습 v21]'));readme.write_text(s.replace('## 먼저 볼 문서\n','## 먼저 볼 문서\n\n'+entry,1),encoding='utf-8');print('Report and README written',flush=True)
if __name__=='__main__':main()
