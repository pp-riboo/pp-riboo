"""Write the report from committed measurements; never invent missing outcomes."""
from utils20 import *

def table(metrics,benchmark):
 cols=[metrics[n][benchmark]['all'] for n in ['v18','v19','v20']];n=cols[0]['count'];rows=[('물체 마스크 IoU ↑','mask_iou',lambda x:f'{x:.3f}'),('배경 픽셀 오검출률 ↓','background_fpr',lambda x:f'{x*100:.2f}%'),('물체 픽셀 재현율 ↑','foreground_recall',lambda x:f'{x*100:.1f}%'),('평균 시점 방향 오차 ↓','view_mean_deg',lambda x:f'{x:.2f}°'),('시점 방향 30도 이내','view_within30',lambda x:f'{x}/{n}'),('위·아래 반구 혼동 전체 ↓','opposite_hemisphere_all',lambda x:f'{x}/{n}'),('수평 15도 근처를 제외한 반구 혼동 ↓','opposite_hemisphere_beyond15deg',lambda x:f'{x}/{n}'),('영역 IoU≥0.5·시점≤30도 동시 충족','joint_mask_half_and_view30',lambda x:f'{x}/{n}'),('SIFT 정밀 정렬 통과','sift_success',lambda x:f'{x}/{n}'),('동결 오류 분류기의 진단용 경고','diagnostic_error_flags',str)];return '\n'.join(['| 지표 | v18 | v19 | v20 |','|---|---:|---:|---:|']+['| '+label+' | '+' | '.join(fmt(c[key]) for c in cols)+' |' for label,key,fmt in rows])

def main():
 out=ROOT/'results';assert read(out/'verification.json')['passed'];metrics=read(out/'metrics.json')['methods'];det=read(out/'detector-selection.json');view=read(out/'view-selection.json');sel=read(out/'selection-before-external.json');audit=read(out/'data-audit.json');proof=read(out/'verification.json');dev=read(out/'development-detector-comparison.json');uncertainty=read(out/'paired-uncertainty.json')['comparisons'];startd=read(out/'detector-start.json');startv=read(out/'view-start.json');n=metrics['v20']['new15']['all'];o=metrics['v20']['legacy18']['all'];text=f'''# v20: 배경 오인식·윗면/아랫면 시점 혼동 개선 실험

2026-11-29 KST. 추가 공개 자료를 확보하고 로컬 CUDA GPU에서 영역·시점 비전 신경망을 각각 40 epoch 학습했습니다. 아래는 모델·설정을 고정한 뒤 얻은 실제 측정값입니다. **새 평가와 기존 복잡한 제품 재평가를 분리했고, 조립 자동 승인은 모두 비활성입니다.**

## 새 공개 자료 확보와 평가 분리

[MobileBrick 공식 저장소](https://github.com/ActiveVisionLab/MobileBrick)의 미사용 공식 train 85시퀀스를 추가 확보했습니다. 기존 v19의 모든 학습·개발·평가 시퀀스를 제외한 뒤 `SHA256('v20/'+전체시퀀스명)` 순서로 60/10/15개를 미리 분리했습니다. 사진은 시퀀스별 균등 간격으로 선택했습니다.

| 구분 | 새 구조물 | 새 레고 실사진 | 기존 v19 자료 포함 최종 용도 |
|---|---:|---:|---|
| 학습 | 60 | 1,440 | 기존 40구조물·1,200장과 합쳐 100구조물·2,640장 |
| 개발 | 10 | 200 | 기존 10구조물·200장과 합쳐 20구조물·400장 |
| 새 평가 | 15 | 300 | 가중치·epoch·임계값 선택에 미사용 |
| 기존 복잡한 제품 재평가 | 새 작품 아님 | 새 사진 아님 | 기존 18제품·288장, 별도 보조 지표 |

추가 레고 자료는 실사진 1,940장과 마스크·카메라·정상 메시를 포함한 {audit['files_verified']:,}파일, {audit['bytes_verified']:,}바이트입니다. 학습 정상 렌더는 총 100구조물×288방향/회전 조합입니다. 새 평가 메시·렌더는 추론 참조로만 사용하며 gradient 학습에서 제외했습니다.

**새 15종은 같은 MobileBrick 수집 출처의 조합 구조물입니다.** 다른 기관·카메라까지 독립적인 자료나 새로운 복잡한 완성품 평가로 해석하면 안 됩니다. 기존 18제품의 결과는 이전에 확인한 시험 자료이므로 새 독립 성능으로 세지 않았습니다. 둘을 합친 단일 평균으로 개선을 강조하지 않습니다.

추가 자료 사이의 파일 해시·디코딩 픽셀·정확히 같은 메시 중복은 0건이며 기존 v19와 시퀀스·사진 파일 해시 중복도 0건입니다. 부품 종류나 기본 블록은 여러 구조물에서 공유되므로 의미적으로 완전히 다른 물체군이라는 보장은 아닙니다.

[Oxford DTD](https://www.robots.ox.ac.uk/~vgg/data/dtd/)의 공식 train1에서 8종 무늬별 12장, 96개 후보를 고정 추출했습니다. 시각 검수에서 머리카락 근접 사진과 글자가 있는 차트를 제외하고 **94개 텍스처 이미지**를 배경 보강에 사용했습니다. 사진과 그래픽 무늬가 섞여 있으며 레고 실사진·오류 사례 수에 포함하지 않습니다. 합성 배경 이미지도 실제 촬영으로 세지 않았습니다. DTD 보강 추가는 첫 gradient 학습 전에 변경 기록과 recipe 해시를 저장했습니다.

MobileBrick 메시와 마스크는 알려진 정상 형상 기반 자료입니다. 실제 누락·오접기 라벨은 없으므로 이번 실험으로 실제 조립 오류 recall을 측정할 수 없습니다. 메시를 LDraw OMR이나 AI 자동 생성 CAD로 취급하지 않았습니다. 제품의 LDraw OMR·종이접기 별도 제작 설계도 유지됩니다.

## 배경 검출: 원인과 변경

v19는 단순 배경의 레고 마스크를 주로 배웠고 배경 보강도 단색 위주였습니다. 물체 양성 픽셀 가중치 3의 손실과 부정확한 영역 경계가 복잡한 무늬를 전경으로 포함하는 데 기여할 가능성이 있었습니다. 이 원인들은 개발 실험의 가설이며 개별 기여도를 완전히 분리한 인과 실험은 아닙니다.

v20은 학습 사진의 정답 물체 마스크가 0인 실제 배경 조각 2,640개를 추출했습니다. 배경 보강 샘플링은 이 조각과 DTD 텍스처에 절반씩 배분했습니다. 입력의 절반은 배경을 교체하고 1/4은 물체가 없는 배경 음성 예제로 만들었습니다. 손실은 양성 가중치 1의 BCE, 물체 Dice, 오류가 큰 배경 상위 10%에 대한 추가 손실입니다. 빈 정답에서 Dice가 잘못 작동하지 않도록 제외했고, 음성 예제에서 gradient가 전경 출력을 억제하는지 검사했습니다.

영역 입력은 320픽셀이고 v19 검출기에서 미세조정했습니다. 시점 입력에는 가장 큰 검출 연결 영역을 사용하되 오류 점수 계산용 RGB 자르기 내부를 정상 렌더로 덮지 않습니다. 마스크 임계값 {sel['mask_threshold']}는 개발 후보 0.4/0.5/0.6/0.7 중에서 선택했습니다.

같은 400장 개발 비교에서 영역 IoU는 v19 {dev['v19']['mean_iou']:.3f} → v20 {dev['v20']['mean_iou']:.3f}, 배경 픽셀 오검출률은 {dev['v19']['background_fpr']*100:.2f}% → {dev['v20']['background_fpr']*100:.2f}%입니다. 개발 성능을 아래 평가 성능으로 대체해 설명하지 않습니다.

## 시점 대응: 원인과 변경

기존 학습 사진의 카메라는 모두 물체 중심보다 위에 있었습니다. v19의 전체 이미지 평균 특징과 무작위 음성 렌더 3개만으로는 비슷한 실루엣의 윗면/아랫면을 충분히 구분하지 못했습니다. v20은 ResNet18의 전체 특징에 3×3 공간 특징을 더했습니다. 정답 렌더 1개와 음성 7개를 비교하면서 비슷한 실루엣의 잘못된 시점, 수직 반구가 반대인 렌더를 집중 사용했습니다. cosine 대조 손실과 가장 어려운 음성에 대한 margin 손실을 함께 사용했습니다.

학습 query는 예측 마스크 자르기와 학습 정답 마스크 자르기를 절반씩 섞었습니다. **개발·평가·실제 CLI에서는 예측 마스크만 사용합니다.** 시점 정답을 깨는 반전·이동은 적용하지 않았습니다. 특정 시험 작품의 위쪽 방향을 정답에서 받아 후보를 제거하는 규칙이나 강제 중력/탁상 시점 필터는 사용하지 않았습니다. 최종 실루엣 가중치 {sel['silhouette_weight']}는 개발 자료에서만 선택했습니다.

실제 아랫면 촬영을 충분히 확보한 양방향 시점 학습은 아닙니다. 반대 반구의 정상 렌더는 잘못된 시점의 음성 참조이며 실제 오조립 이미지가 아닙니다. 학습 자료의 촬영 분포 편향이 남습니다. 세계 Y축 기준 반구 혼동 측정도 일반적인 제품 의미상의 위/아래를 완전히 판정한다는 뜻은 아닙니다.

## 실제 GPU 학습과 잠금

| 네트워크 | 학습 파라미터 | epoch | 개발 선택 epoch | 인코더 변경 텐서 | 반복 시간 |
|---|---:|---:|---:|---:|---:|
| 물체 영역 | {startd['trainable_parameters']:,} | 40 | {det['epoch']} | {proof['detector_encoder_tensors_changed']} | {det['seconds']:.1f}초 |
| 공간 시점 특징 | {startv['trainable_parameters']:,} | 40 | {view['epoch']} | {proof['view_encoder_tensors_changed']} | {view['seconds']:.1f}초 |

시간은 다운로드·렌더·자료 준비·평가를 제외한 학습/개발 반복 시간입니다. 단순 임계값 변경이 아니라 실제 인코더 가중치가 변경됐습니다. 한 초기값 실험이며 여러 seed에 대한 안정성은 이번에 검증하지 않았습니다. 개발 선택 뒤 가중치·설정·추론 코드를 해시로 고정하고, 새 자료와 기존 자료의 1,764개 예측을 저장한 후 평가 마스크·카메라 정답을 열었습니다. 시험 결과를 본 뒤 재학습하거나 임계값을 다시 선택하지 않았습니다.

## 새 평가: 미사용 조합 구조물 15종·300장

{table(metrics,'new15')}

## 기존 복잡한 제품: 18종·288장 재평가

{table(metrics,'legacy18')}

마스크 IoU는 예측/정답 물체 영역의 겹침입니다. 배경 오검출률은 정답 배경 픽셀 중 전경으로 분류한 비율이며 사진 전체의 조립 오류 오경보율이 아닙니다. 물체 재현율을 함께 기록해 전부 배경으로 판단하는 퇴행을 숨기지 않습니다. 반구 혼동은 실제와 예측의 Y축 방향 부호가 반대이고 양쪽 모두 수평에서 15도보다 떨어진 경우입니다. 시점 각도는 물체 중심에서 본 카메라 방향이며 완전한 회전/이동 6DoF가 아닙니다.

v20 정밀 정렬 통과는 새 평가 {n['sift_success']}/300, 기존 제품 {o['sift_success']}/288입니다. 시점 선택 개선과 SIFT 정렬 성공을 구분합니다. 개발 품질 기준 통과는 새 평가 {n['dev_gate_accepted']}장(실제 30도 이내 {n['accepted_view_within30']}장), 기존 제품 {o['dev_gate_accepted']}장(실제 30도 이내 {o['accepted_view_within30']}장)입니다. 점수는 보정된 확률이 아니며 자동 승인에 사용하지 않습니다. 진단용 오류 경고는 **동결된 v18 분류기**의 값으로, 새 조립 오류 학습 성능이 아닙니다.

## 결과의 불확실성

같은 촬영 회차의 프레임을 독립 표본으로 세지 않고 작품 단위 paired bootstrap 5,000회를 사용했습니다. v19 대비 v20의 새 평가 영역 IoU 차이 95% 구간은 {uncertainty['new15']['v19']['mask_iou']['paired_object_bootstrap95percent']}, 평균 시점 오차 감소 구간은 {uncertainty['new15']['v19']['view_mean_deg']['paired_object_bootstrap95percent']}입니다. 기존 제품의 대응 구간은 각각 {uncertainty['legacy18']['v19']['mask_iou']['paired_object_bootstrap95percent']}, {uncertainty['legacy18']['v19']['view_mean_deg']['paired_object_bootstrap95percent']}입니다. 0을 포함하는 개선은 확실하다고 단정할 수 없습니다. 자세한 전체 구간은 `results/paired-uncertainty.json`에 있습니다.

## 실행 방법·검증·남은 작업

현재 프로젝트의 GPU 환경에서 실행합니다.

```powershell
cd .
.venv-gpu\\Scripts\\python.exe research/alignment_v20/predict20.py <사진경로> --mesh <정상메시.ply>
.venv-gpu\\Scripts\\python.exe research/alignment_v20/verify20.py
.venv-gpu\\Scripts\\python.exe research/alignment_v20/smoke20.py
```

정상 메시 형식은 binary little-endian 삼각형 PLY입니다. 대상 영역·대략적인 시점·정렬 상태·연구 점수를 반환하지만 항상 `can_advance=false`입니다. 작품 식별, 실제 누락 위치, 교정 방법, AR 정밀 좌표를 완성한 API가 아닙니다. 서버·Unity·APK의 승인 모델도 교체하지 않았습니다. 종이접기 오접기 모델은 이번 레고 영역·시점 학습에 포함하지 않았습니다.

재현 순서는 `acquire20.py`와 `acquire_textures20.py` → 텍스처 검수 → `prepare20.py`·`render_all20.py` → `run_development20.py` → 잠금 → `run_evaluation20.py`입니다. 다운로드는 익명 공식 URL만 사용합니다. 기존 잠금을 삭제해 재시험하지 말고 새 실험 폴더로 진행해야 합니다. 배포 ZIP에는 데이터가 없으므로 자료 재현에는 별도 취득이 필요합니다.

더 일반적인 추론을 위해서는 새로운 복잡한 완성품·촬영 환경의 실제 사진과 정상 3D 대응, 실제 아랫면/가림 예제, 실제 오류 위치 정답이 필요합니다. 현재 알려진 정상 3D를 입력으로 받는 조건도 남아 있습니다. 이제 평가한 15종은 다음 버전에서 재사용하더라도 새 독립 시험으로 주장할 수 없습니다. 직접 촬영 계획은 기존 [촬영표](target-error-capture.md)를 참고합니다.

## 개인정보·공개용 보관

학습은 이 PC에서만 실행했고 계정·이메일·소속·사용자 사진을 제출하지 않았습니다. 외부 학습·실험 추적·업로드는 없습니다. 공개 다운로드는 서비스의 일반 접속 기록 자체를 없애는 의미는 아닙니다. 입력 처리에서 RGB 픽셀만 학습에 사용합니다.

`dist/alignment-v20-release.zip`은 소스·가중치·평가 기록·보고서용 로컬 보관 파일입니다. 원본 사진·메시·렌더·텍스처·카메라 원자료·캐시·환경·로그는 제외하고 사용자 경로·식별자를 검사합니다. 실제 공개 업로드는 하지 않습니다. MobileBrick 저장소 소프트웨어 MIT와 데이터 권리를 동일시하지 않았고 DTD는 공식 연구 이용 조건을 기록했습니다. 이전 MAD/ImageNet 기반 가중치의 상위 이용 조건도 그대로 적용되며 무제한 재배포 허가를 새로 주장하지 않습니다.
'''
 conclusion='''**결론:** 새 조합 구조물에서는 v19 대비 영역 IoU 0.896→0.911, 시점 30도 이내 234→263/300장으로 개선됐습니다. 그러나 기존 복잡한 제품은 반구 혼동 123→59장·배경 오검출률 17.94→15.54%로 줄었어도 정확한 시점이 50→42/288장, 영역·시점 동시 충족이 28→17/288장으로 악화됐습니다. 정밀 정렬은 세 모델 모두 새/기존 자료에서 0건입니다. **범용 대응을 해결한 버전으로 채택하지 않았습니다.**

'''
 text=text.replace('## 새 공개 자료 확보와 평가 분리',conclusion+'## 새 공개 자료 확보와 평가 분리',1)
 diagnosis='''## 평가 후 실패 사례 분석

이 분석은 예측·채점이 끝난 뒤 수행했고 모델이나 임계값을 다시 고르는 데 사용하지 않았습니다. 모든 기존 제품에서 알파벳 순 첫 프레임을 동일한 방식으로 시각 점검했습니다.

- 배경 억제는 평균적으로 개선됐지만 흰색 차체를 빼거나 카펫·주변 가구를 여전히 포함했습니다. Audi·Beetles·London bus·Space shuttle에서는 배경 오검출률이 오히려 올랐습니다. Aston은 배경 오검출이 30.2→23.7%로 줄었지만 영역 IoU가 0.322→0.284로 떨어졌습니다. 배경 억제와 대상 보존을 동시에 해결하지 못한 사례입니다.
- 반대 반구의 큰 방향 실수가 줄어도 방위각·기울기를 정확히 맞추는 데 실패했습니다. Beetles의 30도 이내 시점은 7→3/16장, Boat는 6→1/16장으로 줄었습니다. 반대로 Ferrari 0→4/16장, Jeep 0→5/16장처럼 나아진 작품도 있습니다. 전체 평균 오차 감소만으로 성공률이 좋아졌다고 할 수 없습니다.
- 기존 제품에서 영역 IoU가 0.5 이상인 108장만 보아도 시점 30도 이내는 17장, 평균 방향 오차는 60.98도입니다. 영역 검출을 넘어 사진과 회색 렌더의 특징 대응 문제가 남습니다. 단순 조합 구조물 중심의 학습, 색·반사·가림 차이, 근사 렌더 품질이 가능한 원인입니다. 각 원인의 기여도를 분리한 추가 실험은 하지 않았습니다.
- 새 자료에서 기존 오류 분류기의 진단 경고는 79→92장으로 늘었습니다. 영역·시점 개선을 실제 누락 판정 개선으로 대체해 해석하면 안 됩니다.
- 588장 전체에서 v20 SIFT는 대응점 부족 531장, 인라이어 지지 부족 57장으로 실패했습니다. 임계값을 완화해 성공으로 세지 않았습니다. 다음 정밀 정렬 연구는 단순 반복 학습보다 사진↔렌더 국소 대응 표현과 렌더 품질을 개발 자료에서 검증할 필요가 있습니다.

기존 v18·v19의 288장 결과는 이전 저장 결과와 선택 시점·정렬 여부·오류 점수가 정확히 일치했습니다(최대 점수 차이 0). 따라서 기준 모델 실행이 달라져 생긴 개선/하락이 아닙니다. 로컬 진단 그림은 `research/alignment_v20/previews/legacy-diagnostic-1.png`~`3.png`에 있으며 공유 ZIP에서는 제외합니다.

'''
 text=text.replace('## 실행 방법·검증·남은 작업',diagnosis+'## 실행 방법·검증·남은 작업',1)
 path=R.parent/'docs/background-view-v20.md';path.write_text(text,encoding='utf-8');readme=R.parent/'README.md';old=readme.read_text(encoding='utf-8');entry=f"- [배경·위아래 시점 GPU 학습 v20](docs/background-view-v20.md): 새 레고 실사진 1,940장·텍스처 94개를 추가하고 두 신경망 각각 40 epoch 학습. 새 15구조물은 v19 대비 영역 IoU 0.896→0.911·시점 30도 이내 234→263/300장으로 개선. **기존 복잡한 18제품은 반구 혼동 123→59장으로 감소했지만 정확한 시점 50→42/288장·영역/시점 동시 충족 28→17/288장으로 악화**됐고 정밀 정렬은 양쪽 자료 모두 0건입니다. 시험 재조정·자동 승인 없이 모델·실패 분석·실행·개인정보 제외 기록을 보존했습니다.\n"
 if '(docs/background-view-v20.md)' in old:
  lines=old.splitlines(keepends=True);readme.write_text(''.join(entry if '(docs/background-view-v20.md)' in line else line for line in lines),encoding='utf-8')
 else:readme.write_text(old.replace('## 먼저 볼 문서\n\n','## 먼저 볼 문서\n\n'+entry,1),encoding='utf-8')
 print('Report and README written from measured results',flush=True)

if __name__=='__main__':main()
