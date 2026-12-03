"""Generate comparable tables without disguising changed evaluation conditions."""
from common import *
from decision import aggregate

def main():
    lm=read(ROOT/'results/lego/metrics.json');om=read(ROOT/'results/origami/metrics.json');old=read(R/'recall_v8/results/lego/comparison.json');v8=old['arms']['v8_retrained_development_threshold']['full_raw'];oldrows=old['rows']['v8_retrained_development_threshold'];newrows=read(ROOT/'results/lego/tuned_last_block-predictions.json');selection=read(ROOT/'results/calibration/selection.json');proof=read(ROOT/'results/verification.json');diagnostics={}
    for cat in sorted({r['category'] for r in newrows}):
        rs=[r for r in newrows if r['category']==cat];oldcat=[r for r in oldrows if r['category']==cat];diagnostics[cat]={'v8':aggregate(oldcat),'v10':aggregate(rs),'normal_score_median':float(np.median([r['score'] for r in rs if not r['label']])),'missing_score_median':float(np.median([r['score'] for r in rs if r['label']])),'threshold':rs[0]['threshold'],'missing_missed':sum(r['label'] and not r['raw_error'] for r in rs),'retake_count':sum(r['requires_retake'] for r in rs),'missing_hits_with_failed_registration':sum(r['label'] and r['raw_error'] and r['requires_retake'] for r in rs)}
    dump(ROOT/'results/diagnostics.json',diagnostics)
    def line(name,m,iou):return f"| {name} | {m['hits']}/124 | {m['false_alarms']}/30 | {m['macro_f1']:.4f} | {m['category_mean_auc']:.4f} | {iou:.4f} |"
    table='\n'.join([line('v8 기존',v8,.1298529),line('v10 DINO 고정 + 판정·위치층 학습',lm['frozen_dino'],lm['frozen_dino']['mean_positive_iou']),line('v10 DINO 마지막 블록 미세조정',lm['tuned_last_block'],lm['tuned_last_block']['mean_positive_iou'])])
    cats='\n'.join(f"| {cat} | {d['v8']['hits']}/{d['v8']['missing']} · {d['v8']['false_alarms']}/5 | {d['v10']['hits']}/{d['v10']['missing']} · {d['v10']['false_alarms']}/5 | {d['v10']['category_mean_auc']:.3f} | {d['normal_score_median']:.3f} / {d['missing_score_median']:.3f} | {d['threshold']:.3f} |" for cat,d in diagnostics.items())
    text=f'''# 미학습 작품 일반화 실험 v10

2026-11-28. 공개 자료와 CUDA GPU에서 실행한 연구 결과입니다. **여러 작품의 실제 조립 오류를 자동 판정하는 목표는 아직 달성하지 못했습니다.** 기존 v8을 유지하고 v10은 연구 후보로 보관합니다. 서버·APK·AR 승인 경로를 교체하지 않았습니다.

## 목표와 이번 변경

새 작품의 오류 사진을 미리 학습하지 않아도, 그 작품의 정상 기대 상태를 참고하여 차이를 찾는 것이 목표입니다. 정상 참조나 기대 상태가 없으면 ‘부품 누락’과 ‘다른 설계’를 구분할 수 없습니다. 숨겨진 부품의 존재도 단일 사진으로 확인할 수 없습니다.

이전 v8/v9는 제외 작품의 오류 사진을 학습에서 뺐지만, 해당 작품의 정상 사진은 경사 학습에 포함했습니다. 이번 v10은 **시험 작품과 개발 작품의 정상·오류 사진 모두 경사 학습에서 제외**했습니다. 여섯 작품군을 번갈아 시험하고 다음 작품군으로 모델·임계값을 선택하며 나머지 네 작품군만 학습합니다. 해당 작품 정상 참조는 검사 시에만 사용합니다. 따라서 v8 비교는 조건이 다른 참고 비교이며, 엄밀하게 동일 조건의 개선이라고 부를 수 없습니다.

공개 DINOv2 ViT-S/14 with registers를 도입했습니다. 앞의 11개 블록은 고정해 특징을 캐시하고 마지막 Transformer 블록과 판정층을 실제 GPU 미세조정했습니다. 레고 학습 파라미터는 **1,811,074개**, 종이접기는 **1,800,641개**입니다. 비전 블록 고정 대조군도 각각 학습했습니다. 사전학습 데이터와 평가 작품의 중복 여부는 알 수 없으므로 전 세계 데이터 기준 ‘완전 미노출’이라고 주장하지 않습니다.

## 레고 결과

실제 MAD-Real 누락124장·정상30장, 총154장의 기존 시험 자료입니다. 여러 차례 재사용한 사진이며 독립적인 최종 시험이 아닙니다. 아래 수치는 정렬 실패를 포함한 연구 원점수 기준입니다.

| 모델 | 누락 검출 | 정상 오경보 | Macro-F1 | 작품별 평균 AUC | 오류 위치 IoU |
|---|---:|---:|---:|---:|---:|
{table}

동일한 v10 분리·구조에서는 마지막 블록 미세조정이 고정 대조군보다 검출77→80건, 오경보16→12건으로 개선됐습니다. 하지만 v8보다 경고가 훨씬 많고 AUC와 위치 정확도는 낮습니다. **검출80건만을 근거로 v8보다 우수하다고 해석하면 안 됩니다.** 정렬에 성공한131장만 보면 미세조정 모델은 누락64/108건·오경보6/23건입니다. 정렬 실패23장은 실제 추론에서 재촬영을 요구합니다. 실패한 누락16장은 원점수에서 모두 경고로 잡혔지만 유효한 판정으로 제공하지 않습니다.

| 작품 | v8 검출 · 오경보 | v10 미세조정 검출 · 오경보 | v10 AUC | 정상 / 누락 점수 중앙값 | 임계값 |
|---|---:|---:|---:|---:|---:|
{cats}

### 원인 분석

- Scorpion은2→17건으로 검출이 늘었지만 오경보0→3건이고 AUC0.400입니다. 정상에 더 높은 점수를 주는 경우가 많으므로 실제 구분력이 좋아졌다고 볼 수 없습니다. 가림 자체의 정답 라벨은 없어 가림별 성능은 측정하지 못했습니다.
- Elephant는 정상5장 모두 오경보이고 AUC0.233입니다. 이 작품군에서는 특징·정상 대응의 문제가 임계값 문제와 함께 남아 있습니다.
- Pig는 AUC0.682인데 검출0건입니다. 다른 개발 작품에서 정한 임계값이 이 작품으로 옮겨오지 않는 문제가 드러납니다. 반대로 Parrot은23/23건·오경보1/5건이므로 작품마다 동작 차이가 큽니다.
- DINO 마지막 층은24×24 패치이며 작은 부품과 정확한 윤곽에는 거칩니다. 2D affine은 깊이·시점 변화·가림을 완전히 보정하지 못합니다. 이는 남은 한계이며 이번 실험에서 개별 원인 기여도를 분리 측정한 것은 아닙니다.
- 개발 정상 사진은 작품당5장뿐입니다. 정상1장의 판정 변화가 오경보율20%p가 되어 임계값 선택이 불안정합니다. 같은 실물의 여러 시점 사진을 독립 조립 사례처럼 해석하지 않습니다.

### 정상 사진 보정 후속 검사

첫 결과를 본 뒤 별도 `calibration-protocol.json`을 고정한 탐색 실험입니다. 학습에서 제외한 작품당 정상10장으로 점수 분위수50/70/80/90/95/100% 임계값을 만들고, 개발셋 F2와 오경보 제한으로 선택했습니다. 이 단계는 **추가 딥러닝이 아니라 추론 임계값 보정**입니다. 12개 모델 모두 원래 임계값이 선택되어 시험 결과도 그대로였습니다. 시험 정답으로 좋은 임계값을 골라 교체하지 않았습니다. 낮은 AUC는 단순 임계값 조정만으로 고칠 수 없습니다.

## 종이접기 결과

PurelandFold 정상337장·27작품을 기존과 동일하게 학습19작품230장 / 개발4작품43장 / 시험4작품64장으로 분리했습니다. 시험 작품은 car, girl, heart, santa_hat입니다. **실제 오접기 사진과 정답이 없어 오접기 모델은 여전히 unavailable입니다.** 아래는 정상 시연 사진의 상대 진행률 오차입니다. 정확도·오접기 검출률·정확한 단계 번호가 아닙니다.

| 모델 | 시험 MAE, 낮을수록 좋음 | 시험 RMSE |
|---|---:|---:|
| 기존 MobileNet 진행률 모델 | 0.119651 | 0.175123 |
| DINO 고정 + 회귀층 | {om['frozen_dino']['mae']:.6f} | {om['frozen_dino']['rmse']:.6f} |
| DINO 마지막 블록 미세조정 | {om['tuned_last_block']['mae']:.6f} | {om['tuned_last_block']['rmse']:.6f} |

MAE는11.97%p→11.10%p, 약0.86%p 감소했습니다. car는0.2203→0.1347로 개선됐지만 heart는0.0742→0.1016, girl은0.0915→0.1063으로 악화됐습니다. 정상 진행률의 평균 개선을 실제 오접기 판정 개선으로 바꾸어 설명하지 않습니다.

## 실행과 재현

프로젝트 루트에서 실행합니다. GPU 환경은 Torch2.6.0+cu124 / torchvision0.21, 프로젝트의 `research/pose_v6/.deps`를 사용합니다. 인터넷 없는 추론을 지원하며 DINO 코드·가중치는 로컬 경로에서만 불러옵니다.

```powershell
.\\.venv-gpu\\Scripts\\python.exe research/generalization_v10/run.py verify
# Scorpion 평가용: 이 체크포인트는 Scorpion과 개발 작품 Unicorn 전체를 경사 학습에서 제외함
.\\.venv-gpu\\Scripts\\python.exe research/generalization_v10/run.py predict lego photo.jpg --reference normal.jpg --checkpoint research/generalization_v10/results/lego/tuned_last_block-Scorpion.pt
.\\.venv-gpu\\Scripts\\python.exe research/generalization_v10/run.py predict origami photo.jpg --checkpoint research/generalization_v10/results/origami/tuned_last_block.pt
```

레고 체크포인트는 각각 네 작품군으로 학습한 연구용 폴드입니다. 이름 없는 새 작품의 최적 폴드를 자동으로 고르거나 여섯 폴드 앙상블의 성능을 검증한 것은 아닙니다. `raw_research_score`는 보정된 확률이 아닙니다. 정렬 실패 시 `missing_candidate=null`, `requires_retake=true`; 모든 추론은 `status=uncertain`, `can_advance=false`입니다. 종이접기는 `error_score=null`입니다. 위치 출력은 열지도 좌표이며 부품 ID나 검증된 수정 동작이 아닙니다.

학습 순서는 `acquire.py` → `run.py prepare` → `run.py train` → `run.py calibrate` → `run.py verify`입니다. 이미 완료된 버전은 덮어쓰기를 거부합니다. 재학습은 복제한 새 실험 디렉터리·새 프로토콜에서 해야 합니다. 첫11블록 캐시 덕분에 전체 사전학습보다 짧습니다. 특징 준비78.25초, 레고12개 모델 학습·평가{lm['seconds']}초, 종이접기2개 모델{om['seconds']}초였습니다. 장시간 사전학습을 이 시간 안에 수행했다는 의미가 아닙니다.

검증: 체크포인트14개, 레고 점수308개·오류 마스크248개, 종이접기 점수128개 재계산; 원본 사진 CLI8건; 학습 제외 작품·참조 경로 검사; 미세조정7개 모델의 비전 블록 변화와 고정7개 모델의 불변성 확인. 기존 v8/v9 배포 ZIP 체크섬도 그대로입니다.

## 다음에 필요한 데이터와 실험

작품 선정 전에도 다양한 작품군의 정상 상태와 실제 오류를 모으고, **작품·실물 제작 회차·촬영 세션 단위**로 분리할 수 있습니다. 원본을 무조건 늘리기보다 현재 빠진 비교 자료가 필요합니다. 초기 시연용 작품2+2종을 이번 실험으로 확정하지 않았습니다.

1. 레고: 같은 카메라·시점에서 정상→부품1개 제거→복구 세 장을 한 묶음으로 촬영합니다. 부품 위치 마스크, 부품이 보이는지/일부 가려졌는지/안 보이는지, 기대 조립 상태를 기록합니다. 누락 외에 위치 이동·잘못된 방향은 별도 오류 종류로 라벨링합니다. 배경·조명만 다른 정상 사진도 필요합니다.
2. 종이접기: 정상 상태→실제 잘못 접기→수정 후 정상 묶음이 필요합니다. 잘못된 접는 선, 방향 반대, 꼭짓점 불일치, 단계 누락을 구분하고 오류 영역과 정상 참조를 연결합니다. 단순히 다음 단계 사진을 현재 단계의 오접기로 라벨링하지 않습니다. 실제 오류는 사람이 확인해야 합니다.
3. 일반화용 소규모 시작안: 분야별8~12개 작품 후보를 다양하게 선택하고, 최소3회 독립 제작·3시점으로 촬영합니다. 작품당3~5개 중요한 상태에서 정상과 실제 오류를 짝지어 수집합니다. 이는 권장 설계이며 작품이나 팀 결정을 확정한 것이 아닙니다. 마지막2~3개 작품과 한 촬영 회차는 개발 중 열어보지 않는 최종 시험으로 보관합니다.
4. 다음 학습은 얕은 층의 고해상도 특징+정상 참조 대응, 다중 시점·가시성 정보, 어려운 정상 예시를 우선 비교합니다. 가려져 관찰할 수 없는 부품은 확정 판정 대신 다른 시점을 요구해야 합니다. 종이접기 오접기 성능은 실제 오류 시험셋 확보 전에는 보고하지 않습니다.

공통 레코드 필드는 `sample_id`, `domain`, `work_id`, `expected_state_id`, `assembly_session_id`, `capture_session_id`, `view_id`, `query_path`, `normal_reference_paths`, `label`, `error_type`, `error_mask_path`, `visibility`, `correction_pair_id`, `split`, `source_url`, `license`, `sha256`입니다. ID는 무작위 비식별 값으로 만들고 이름·이메일·계정·위치·기기 일련번호를 넣지 않습니다. 업로드용 사진은 얼굴·주변 서류를 제외하고 EXIF/GPS를 제거한 사본으로 준비합니다. 이번에는 개인 사진을 사용하지 않았습니다.

## 자료·개인정보·배포 범위

- DINOv2: [공식 모델 카드](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md), 표준 DINOv2 Apache2.0. 정확한 소스 커밋·공개 가중치 URL·체크섬은 `acquisition.json`에 있습니다.
- MAD-Real: [공식 PAD 저장소](https://github.com/EricLee0224/PAD), CC BY-NC-SA4.0. 상업 이용 제한이 남아 있습니다.
- PurelandFold: [FoldingAgent 프로젝트](https://maya-moriya.github.io/origami-page), CC BY4.0. 저자·데이터 설명은 보존한 README에 있습니다.
- 새로 받은 것은 공개 사전학습 코드·가중치이며, 이번 회차 새 원본 학습 사진은0장입니다. 정상/오류 라벨이 검증되지 않은 인터넷 영상은 오류 정답으로 사용하지 않았습니다.
- 개인정보 제출, 개인 사진 학습, 외부 실험 추적, 파일 업로드를 하지 않았습니다. 생성 텍스트·체크포인트 메타데이터에서 로컬 사용자명·프로필·컴퓨터명 일치0건을 확인했습니다. 이는 알려진 문자열 검사이며 모든 종류의 개인정보가 자동으로 탐지된다는 보장은 아닙니다.
- 배포 ZIP은 코드·가중치·결과·이용조건만 포함하고 원본 사진, 캐시, 로그, 가상환경은 제외합니다. 자동 게시하지 않습니다. 종이접기 실제 오접기 및 범용 조립 승인 기능은 포함하지 않습니다.
'''
    (R.parent/'docs/generalization-v10.md').write_text(text,encoding='utf-8')
    readme=R.parent/'README.md';s=readme.read_text(encoding='utf-8');marker='## 공개 자료 학습 결과\n';intro='\n미학습 작품 일반화 목표로 **v10 DINOv2 GPU 미세조정**을 추가했습니다. 평가 작품의 정상 사진까지 경사 학습에서 제외했습니다. 레고 누락80/124건·오경보12/30건으로 v8의44건·4건보다 경고가 늘고 위치 정확도는 낮아 **v8을 유지**합니다. 종이접기 정상 진행률 MAE는0.119651→0.111002로 소폭 개선됐으며 실제 오접기는 학습·평가할 정답 데이터가 없어 아직 지원하지 않습니다. [v10 결과·실행·일반화용 자료 준비 안내](docs/generalization-v10.md)에 상세 비교, 검증 결과, 다음 작업을 기록했습니다. 새 모델은 연구용이며 승인 기능에 연결하지 않았습니다.\n'
    if 'v10 DINOv2 GPU 미세조정' not in s:s=s.replace(marker,marker+intro)
    s=s.replace('최신 v9는 실제 비전 합성곱','v9는 실제 비전 합성곱');readme.write_text(s,encoding='utf-8')
    print('REPORT WRITTEN',flush=True)

if __name__=='__main__':main()
