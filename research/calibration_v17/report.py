import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from calibration import *

def main():
    out=ROOT/'results';v15=read(R/'calibration_v15/results/expanded/metrics.json')['ensemble'];v16=read(R/'robust_v16/results/multiscale/metrics.json')['ensemble'];experiments={family:read(out/family/'metrics.json') for family in ['v15','v16']};primary=experiments['v16']['reference_bank-ensemble'];secondary=experiments['v15']['reference_bank-ensemble'];verify=read(out/'verification.json');versions={'v15':v15,'v16':v16}
    for family in ['v15','v16']:
        for policy in POLICIES:versions[f'v17 {family} / {policy}']=experiments[family][policy+'-ensemble']
    dump(out/'comparison.json',versions);tables='\n'.join(f"| {name} | {m['hits']}/124 | {m['false_alarms']}/30 | {m['macro_f1']:.4f} |" for name,m in versions.items());per='\n'.join('| '+cat+' | '+' | '.join(f"{m['by_category'][cat]['hits']}/{m['by_category'][cat]['missing']} · {m['by_category'][cat]['false_alarms']}/5" for m in [v15,v16,primary,secondary])+' |' for cat in sorted(primary['by_category']));baseline=verify['baseline_reproduction'];times={family:read(out/family/'complete.json')['seconds'] for family in ['v15','v16']};counts=verify['bank_sizes']['v16'];banktable='\n'.join(f"| {cat} | {n} | {read(out/'v16/decisions.json')['reference_bank'][cat]['inner_oof_metrics']['alpha']:.2f} |" for cat,n in counts.items())
    text=f'''# v17: 작품별 정상 분포를 이용한 임계값 보정

2026-11-29. **작품별 기준 보정을 구현하고 실제 GPU 재학습했지만, v15의 낮은 오경보와 검출을 함께 넘는 목표는 달성하지 못했습니다.** 기존 모델과 실험 결과는 보존했고 자동 승인·서버·Unity 모델은 교체하지 않았습니다.

## 결과와 비교

사전에 지정한 주 후보는 `v16 특징 + reference_bank`입니다. v16 대비 오경보9→7건, 검출65→59건입니다. Elephant9→11건으로 회복됐지만 Bird7건은 그대로입니다. v15의58건 검출·오경보2건과 비교하면 실용적인 개선으로 채택할 근거가 부족합니다.

전체 원점수 비교이며 정렬 실패를 포함한 동일154장(누락124장·정상30장)입니다. 실제 사진 추론은 정렬 실패 시 판정null·재촬영입니다.

| 모델 / 정책 | 누락 검출 | 정상 오경보 | Macro-F1 |
|---|---:|---:|---:|
{tables}

`standard` 대조는 새 GPU 학습으로 과거 v15·v16의154개 판정을 각각 그대로 재현했습니다. 최대 점수 차이는 각각{baseline['v15']['max_score_difference']:.3g}, {baseline['v16']['max_score_difference']:.3g}입니다. 비교 구현 오류로 차이가 생긴 것은 아닌지 확인한 대조입니다.

각 셀은 `누락 검출 · 정상 오경보`이며 작품별 정상은5장뿐입니다.

| 작품 | v15 | v16 | v17 주 후보(v16+정상은행) | v17 대조(v15+정상은행) |
|---|---:|---:|---:|---:|
{per}

주 후보의 정렬 성공 부분은 검출{primary['accepted_registration']['hits']}/{primary['accepted_registration']['missing']}건·오경보{primary['accepted_registration']['false_alarms']}/{primary['accepted_registration']['normal']}건입니다. 서로 다른 특징군의 정렬 성공 집합은 같지 않으므로 전체 표와 구분해야 합니다. v15 특징의 정상은행 대조는68건 검출·오경보6건이지만 이를 주 후보였던 것처럼 바꾸거나 작품별로 유리한 후보를 합치지 않았습니다.

## v16 오경보와 Bird·Elephant 미검출 분석

v15가 잡았지만 v16이 놓친 Bird2장·Elephant3장은 모두 해당 v16 시험 정상5장보다 점수가 높았습니다. 새로 잡은 사진도 있으므로 순감소는 Bird1장·Elephant2장입니다. v16 전체 미검출 중 정상 시험 최대점수를 넘는 사례는 Bird13장·Elephant6장이었습니다. 이는 **정상/누락 순위가 좋아도 다른 작품에서 선택한 경계가 맞지 않을 수 있음**을 보여주는 사후 진단입니다. 시험 정상 최대점수를 새 임계값으로 쓰지 않았습니다.

v16에서 v15 대비 늘어난 오경보7장 모두에서 작은 영역 특징의 선형 로짓 기여도가 양수였습니다. Parrot 정상 사진에서는 작은 영역 특징이 다른 특징의 음수 기여를 상쇄하는 사례도 확인했습니다. 작은 실제 누락뿐 아니라 정상의 국소 차이도 오류 증거로 반영됐습니다. 이것은 모델 계산의 분해이며 작은 특징만의 독립적인 인과효과를 입증하는 실험은 아닙니다. 사진별 값은 `results/v16-diagnosis.json`에 있습니다.

## 이번 구현: 시험 정답 없이 작품별 기준 만들기

비전 특징과 정렬을 고정하고 정상 점수 분포 보정만 비교했습니다. v15는109특징·110파라미터 판정층, v16은199특징·200파라미터 판정층입니다. 각각 과거와 동일한 손실/초기값/학습 데이터를 사용하고, 새로운 보정 정책에 필요한 규제강도만 내부 검증으로 선택했습니다.

- `standard`: 과거처럼 정상 지원10장의 중앙값/분산으로 로짓을 보정하고 내부 검증에서 경계를 정합니다.
- `cal10`: 정상 지원10장을 하나씩 제외한 정상 점수들과 검사 점수를 직접 비교합니다. 표본10개라 순위 구간이 거칩니다.
- `reference_bank`: 정상 참조 사진 중 정렬에 성공한 서로 다른35~47장의 점수 분포를 사용합니다. 이 사진들은 현재 평가 작품에 대해서는 경사 학습이 아닌 정상 지원으로만 쓰입니다. 정상 지원10장·시험 사진과 해시가 겹치지 않고, 자신이나 같은 해시 사진을 참조한 사례도0건입니다.

검사 사진보다 점수가 같거나 높은 정상 사진 수를 `k`, 정상 자료 수를 `N`이라 할 때, 경험적 꼬리 비율은 `(1+k)/(N+1)`입니다. 이 비율이 내부 검증으로 정한 `alpha`보다 작으면 누락 후보로 표시합니다. 이는 오류 확률이나 통계적 오경보 보장값이 아닙니다. 참조를 공유하는 사진들이 독립·동일분포라는 보장도 없습니다.

주 후보의 정상 표본 수와 선택값은 다음과 같습니다. 작품 이름에 맞춰 수동 지정한 값이 아니라, 그 작품을 제외한 내부 검증으로 고른 값입니다.

| 평가 작품 | 정상은행 사진 수 | alpha |
|---|---:|---:|
{banktable}

후보alpha는 학습 전에0,0.05,0.10,0.15,0.20으로 고정했습니다. 평가 작품과 다음 예약 작품의 오류 정답은 경사 학습·모델 선택·alpha 선택에서 제외했습니다. 나머지4작품 안에서1작품씩 제외한 예측으로 평균 작품F1을 고르되 내부 전체 정상 오경보20%이하·각 작품40%이하 조건을 적용했습니다. 다른 작품의 기존 `test` 역할 오류 사진은 해당 fold의 학습/내부 검증으로 재분할해 사용합니다. 모든 자료의 원래 이름이 `test`라고 해서 전부 사용하지 않았다는 뜻은 아닙니다. **현재 평가 작품의 시험 정답을 사용하지 않는 작품 제외 평가**입니다.

두 특징군·세 정책의 모델과 선택 결과 해시를 모두 잠근 다음 별도 `evaluate.py`에서 외부 작품 시험을 한 번 계산했습니다. 평가 후 추가 학습·후속 정책·임계값 변경은 하지 않았습니다. `evaluation-started.json`, 각 가족의`locked.json`으로 이 경계를 기록했습니다. 반복 호출은 평가 덮어쓰기를 거부합니다. 검증 스크립트의 수치 재계산은 모델을 수정하지 않습니다.

## 왜 정상 분포 보정만으로 해결되지 않았나

주 후보에서 Unicorn 정상3장은 모두 정상은행보다 더 높은 점수로 나와 꼬리 비율이약0.0256이었습니다. 선택alpha0.10보다 작아3장 모두 오경보입니다. Pig 정상2장도 꼬리 비율약0.1458·0.1875로 alpha0.20 아래에 있었습니다. **지원 정상 사진의 분포를 검사 시점의 정상 사진이 충분히 대표하지 못하는 현상**이 남았습니다. 이를 시험 정답으로 보정하지 않았습니다. 정상 사진은 작품별5장에 불과하므로 이 관찰을 안정적인 모집단 오경보율로 해석할 수 없습니다.

분포 보정이 잃어버린 시각 정보를 복구하는 것은 아닙니다. 자세·배경·가림에 따른 정상 차이와 실제 누락이 겹치면 판정 기준만으로 동시에 해결하기 어렵습니다. 진단 자료는 `results/normal-distribution-audit.json`에 있습니다. 순위 점수는 동점이 생겨 AUC가 달라질 수 있어 결과JSON에 별도 원로짓 순위AUC도 기록했습니다.

## 실제로 계속 학습 중인가, 이렇게 반복하면 되는가

**실제 학습은 맞지만 상시 실행 중인 것은 아닙니다.** 요청마다 정해진 실험을 실행하고 끝나면 종료합니다. 백그라운드 자동 학습 작업이나 외부 학습 서비스는 만들지 않았습니다.

v15·v16에서는 공개 합성 자료로 부품 분리 비전 인코더도 미세조정했습니다. v17은 원인을 분리하려고 그 인코더를 그대로 두고, 작은 누락 판정층만 GPU로 재학습했습니다. 이번 판정층 학습 스크립트 시간은 v15특징군{times['v15']:.2f}초·v16특징군{times['v16']:.2f}초이며 검증·사진 추론 시간은 별도입니다. {verify['gpu_trained_heads']}개는 대부분 같은 실험의 규제/초기값/작품 제외 후보인 작은 판정층입니다. 큰 비전모델을210개 새로 학습했다는 뜻이 아닙니다.

실험 횟수가 하나의 모델 지식으로 모두 누적되는 것도 아닙니다. 분리 모델의 일부 회차는 이전 체크포인트에서 시작하지만 판정층 후보는 초기화 후 다시 학습합니다. 실패한 후보는 보존해 비교하고 운영 모델로 승격하지 않습니다. 지금까지 구조/임계값 변경을 같은154장 시험에서 반복 살펴봤으므로, 이 자료는 앞으로 개발용 회귀 비교에 가깝게 취급해야 합니다. 이번에 평가 작품 정답을 선택 코드에서 제외했어도 과거 결과가 설계에 미친 영향까지 지울 수는 없습니다.

**이제는 학습 요청만 반복하는 것보다 데이터와 평가 절차를 바꾸는 것이 우선입니다.** 권장 순서는 다음과 같습니다.

1. 현재154장은 개발용 회귀 자료로 고정하고, 구조/경계를 결정할 때 볼 수 없는 별도 작품·촬영회차 평가 자료를 확보합니다. 새 자료를 확보했다고 가장하거나 이미 독립 평가를 끝냈다고 하지 않습니다.
2. 정상→실제 부품 제거→복구의 같은 시점 자료, 누락 없는 자세/조명/배경 변화, 가림으로 판단 불가능한 자료를 구분합니다. 작품을 미리 확정하지 않아도 여러 작품을 익명ID로 모을 수 있습니다. 합성 부품 영역 사진은 보조 학습용이며 실제 누락 정답의 대체물이 아닙니다.
3. 모델·데이터 버전·선택 기준을 고정하고 학습합니다. 개발 자료에서만 조정하고 별도 평가 결과를 본 후 같은 평가 자료에 다시 맞추지 않습니다. 현재 `train.py`/`evaluate.py` 분리는 이 원칙의 일부를 구현한 것이며 독립 평가 데이터 자체는 아직 없습니다.
4. 검출과 오경보, 작품별 회귀, 판단불가 비율을 함께 통과한 후보만 승격합니다. 실패하면 분석 결과에 맞는 새 자료/학습 신호를 추가합니다. 이번 후보는 승격하지 않았습니다.

촬영표는 기존 `docs/target-error-capture.md`, `docs/capture-plan.md`를 사용합니다. 최소한 익명 작품ID·조립상태·촬영회차·정상/누락/판단불가·정상 대응 사진·누락 부품/위치·가시성을 기록해야 합니다. 이름·얼굴·계정·위치정보를 학습 자료에 넣지 않습니다. 별도 새 자료 수집/라벨링/피드백 시스템이 이 실험으로 완성된 것은 아닙니다.

## 실행·검증·개인정보

```powershell
.\\.venv-gpu\\Scripts\\python.exe research/calibration_v17/predict.py photo.jpg --reference normal.jpg --reference normal2.jpg --work Bird
.\\.venv-gpu\\Scripts\\python.exe research/calibration_v17/predict.py photo.jpg --reference normal.jpg --work Bird --family v15 --policy standard
.\\.venv-gpu\\Scripts\\python.exe research/calibration_v17/verify.py
```

기본값은 주 후보인`--family v16 --policy reference_bank`입니다. 저장된 정상 지원/참조 분포는 공개6작품의 해당 상태용입니다. 다른 작품에 이름만 바꿔 사용할 수 없습니다. 출력은 `source=actual_model_inference`, `status=uncertain`, `can_advance=false`입니다. 정렬 실패는 판정null이며 오류 위치/수정 순서가 검증됐다는 뜻은 아닙니다.

재현 순서는 `audit.py`→`train.py --family v15` 및 `train.py --family v16`→`evaluate.py`→`distribution_audit.py`→`verify.py`입니다. 완료 실험은 덮어쓰기를 거부합니다. 새 실험 폴더와 이전 공개 자료/특징 캐시가 필요합니다. 새 원본 다운로드·종이접기 학습·비전 인코더 학습은 이번 회차에 없습니다.

검증에서 실제 GPU 판정층{verify['gpu_trained_heads']}개의 가중치 변경/학습 제외 작품, 내부 예측{verify['oof_scores']}개, 평가 점수{verify['held_scores']}개, 실제 사진 추론{verify['photo_cli']}건을 확인했습니다. 두 인코더와 v15·v16 공유ZIP 해시도 그대로입니다. 정답을 이용한 임계값 재조정은 없었습니다.

학습은 이PC에서 실행했고 개인 사진·사용자 계정 제출·외부 추적·학습 데이터/가중치 업로드는 하지 않았습니다. 알려진 사용자명·프로필·컴퓨터명 검사 일치0건이며 모든 유형의 개인정보를 완전히 탐지한다는 보장은 아닙니다. 원본 사진·캐시·로그·가상환경은 공유ZIP에서 제외했습니다. 공개 저작자 출처는 보존했습니다. 프로젝트 밖 관련 없는 파일은 수정하지 않았습니다.
'''
    (R.parent/'docs/calibration-v17.md').write_text(text,encoding='utf-8');p=R.parent/'README.md';s=p.read_text(encoding='utf-8');intro='**v17은 비전 인코더를 고정하고 판정층 GPU 재학습과 작품별 정상 점수 보정을 비교했습니다.** 주 후보는59/124건 검출·오경보7/30건(v16:65건·9건, v15:58건·2건)으로 동시 개선에 실패했습니다. 모든 모델/정책을 잠근 뒤 별도 시험 평가를 한 번 실행했고 시험 정답으로 추가 조정하지 않았습니다. [원인·비교·실행·학습 반복의 한계와 다음 데이터·개인정보 검사](docs/calibration-v17.md)를 참고하세요.\n\n'
    if '**v17은 비전 인코더' not in s:s=s.replace('**v16은 공개 자료',intro+'**v16은 공개 자료');p.write_text(s,encoding='utf-8')
    dump(out/'promotion-decision.json',{'promoted':False,'retained':'existing v8 research baseline; v15/v16 preserved','primary':'v16/reference_bank','reason':'Primary false alarms lower than v16 but recall lower; does not outperform v15 low false alarms. No post-test tuning or best-per-category mixture.','encoders_trained':False,'can_advance':False});print('v17 report and README updated',flush=True)
if __name__=='__main__':main()
