from common import *
from decision import aggregate
def main():
    a=read(ROOT/'results/lego/metrics.json');b=read(ROOT/'results/followup/metrics.json');old=read(R/'recall_v8/results/lego/comparison.json');v8=old['arms']['v8_retrained_development_threshold']['full_raw'];v10=read(R/'generalization_v10/results/lego/metrics.json')['tuned_last_block'];candidates={k:v for d in [a,b] for k,v in d.items() if isinstance(v,dict)};labels={'anchor96':'v11 고해상도·기존 참조','matched96':'v11 고해상도·참조 재대응','matched_plus_sim':'v11 참조 재대응+합성 자료','conditioned_real':'v11 후속 정상 차이 보정','conditioned_plus_sim':'v11 후속 정상 보정+합성 자료'}
    lines=[f"| v8 유지 | {v8['hits']} | {v8['false_alarms']} | {v8['macro_f1']:.4f} | {v8['category_mean_auc']:.4f} | 0.1299 |",f"| v10 | {v10['hits']} | {v10['false_alarms']} | {v10['macro_f1']:.4f} | {v10['category_mean_auc']:.4f} | {v10['mean_positive_iou']:.4f} |"]
    lines += [f"| {labels[k]} | {m['hits']} | {m['false_alarms']} | {m['macro_f1']:.4f} | {m['category_mean_auc']:.4f} | {m['positive_iou']:.4f} |" for k,m in candidates.items()]
    table='\n'.join(lines);cats=sorted(a['anchor96']['by_category']);percat='\n'.join('| '+cat+' | '+' | '.join(f"{m['by_category'][cat]['hits']} / {m['by_category'][cat]['false_alarms']}" for m in candidates.values())+' |' for cat in cats)
    small='\n'.join(f"| {labels[k]} | {m['small_defects']['hits']}/53 | {m['small_defects']['mean_iou']:.4f} |" for k,m in candidates.items());p=read(ROOT/'results/verification.json');f=read(ROOT/'results/followup-verification.json');used=set()
    for path in (ROOT/'results/lego').glob('matched_plus_sim-*-all-seen.json'):used.update(x for x in read(path) if 'correspondence_v11/public/' in x)
    decision={'promoted':False,'retained':'v8 existing research baseline','reason':'All five candidate configurations have more false positives and lower localization IoU than retained v8; no balanced unseen-work improvement established. v8 itself remains uncertain, not production approval.','v8_v10_comparison_warning':'v8 used held normal training support; v10/v11 exclude held normals from gradients; v11 additionally requires10 normal calibration photos. Repeated benchmark, not independent final test.'};dump(ROOT/'results/promotion-decision.json',decision)
    text=f'''# 정상 참조 대응·작은 부품 재학습 v11

2026-11-28. **이번 추가 실험은 실용 성능 개선에 실패했습니다. 기존 v8을 유지합니다.** 여러 작품의 누락을 알아서 판정하는 목표는 아직 달성하지 못했습니다. 실패한 후보도 수치와 학습 자료를 보존했으며 서버·Unity·APK·AR 승인 기능을 교체하지 않았습니다.

## 실행한 학습과 자료

공식 [MAD-Sim](https://github.com/EricLee0224/PAD)에서 기존 실사진 시험 작품 Bird/Elephant/Parrot/Pig/Scorpion/Unicorn을 제외한14종의 **이미지4,826장·오류 마스크1,886개**를 추가 확보했습니다. 정상2,940장과 Missing1,886장입니다. 약507MB의 공개 렌더링·편집 렌더링 자료이며 **실제 촬영 오류로 계산하지 않습니다.** CRC와SHA256을 확인했습니다. 이용조건은 CC BY-NC-SA4.0입니다.

원본 전체를 확보한 뒤 작품별 정상24장·Missing40장을 고르게 골라 **학습 후보896장(정상336·오류560)**을 구성했습니다. 기존 실사진460장과 함께1356장의 특징을 준비했습니다. 무작위 균형 샘플링 때문에 후보896장이 모든 체크포인트에 모두 반영된 것은 아닙니다. 최초18개 실험의 전체 학습 실행에서 합성 고유{len(used)}장, 최종 선택 체크포인트들에서는 고유{p['unique_synthetic_images_seen_across_selected_models']}장이 사용됐습니다. 후속12개 실행은 전체 고유{b['synthetic_unique_seen_full_runs']}장, 선택 체크포인트들에는 고유{f['synthetic_unique_seen_selected_checkpoints']}장이 반영됐습니다. 이 수치는 서로 더하면 안 됩니다. 사용 경로를 체크포인트와 실행 기록으로 추적합니다.

GPU는CUDA GPUTiSUPER, Torch2.6.0+cu124입니다. 최초3조건×6폴드=18개 모델은 **ResNet18 layer2 두 잔차 블록과96×96 위치 디코더,545,921파라미터**를 실제 미세조정했습니다. 체크포인트마다 비전 블록15개 텐서의 변경과 BatchNorm 통계 불변성을 확인했습니다. 후속2조건×6폴드=12개 모델은 비전 백본을 고정하고 정상 차이 특징에 **3층 공간CNN3,649파라미터**를 GPU 학습했습니다. 후속을 대형 백본 미세조정으로 표현하지 않습니다.

초기 설정에서 고정된 teacher를 복사하면서 학습용 블록도 고정된 문제를 발견해 실행을 중단했습니다. 해당 부분 실행은 `results/aborted-frozen-context`에 보존하고 모든 비교·공유 묶음에서 제외했습니다. 수정 후 초기 가중치부터 다시 실행했습니다. 당시 시험 평가 전이었으며 테스트에 맞춰 파라미터를 바꾼 것이 아닙니다. `execution-notes.json`에 기록했습니다.

## 비교 조건과 전체 결과

v11은v10처럼 시험 작품과 다음 개발 작품의 정상·오류를 **경사 학습에서 전부 제외**했습니다. 검사 시 정상 참조와 따로 보관한 정상10장으로 보정합니다. v8은 제외 작품의 정상 사진을 학습에 사용했으므로 동일 조건의 엄밀한 비교는 아닙니다. 동일154장(누락124·정상30)을 여러 회차 재사용했고, 후속 실험은 첫 결과를 본 뒤 설계한 탐색입니다. 독립 최종 시험이나 새 실물 제작 회차 성능으로 해석하지 않습니다.

| 모델 | 누락 검출 /124 | 정상 오경보 /30 | Macro-F1 | 작품별 평균 AUC | 위치 IoU |
|---|---:|---:|---:|---:|---:|
{table}

원점수 전체 기준입니다. 실제CLI는 기존 정렬 실패23장에 대해 재촬영을 요구하고 판정값을 `null`로 둡니다. 성공131장(누락108·정상23)의 수치는 각`metrics.json`의`accepted_registration`에 따로 있습니다. 모든 결과는 `uncertain`, `can_advance=false`입니다. 새 후보 어떤 것도v8의 오경보와 위치 정확도를 함께 개선하지 못했습니다.

## Pig와 작품별 결과

아래 각칸은 ‘누락 검출 건수 / 정상 오경보 건수’입니다. 작품별 정상은5장, 누락 수는 Bird22·Elephant18·Parrot23·Pig17·Scorpion23·Unicorn21장입니다.

| 작품 | 고해상도·기존 참조 | 참조 재대응 | 재대응+합성 | 정상 보정 | 정상 보정+합성 |
|---|---:|---:|---:|---:|---:|
{percat}

Pig는v8이4/17건·오경보0/5건, v10이0/17건·0/5건이었습니다. 새 모델은9~14건을 잡지만 대부분 정상5장도 모두 경고합니다. 후속 합성 모델도9/17건·4/5건입니다. **0건을 벗어났다고 누락 판정 문제가 해결된 것은 아닙니다.** Pig AUC도최초0.141~0.306, 후속0.318~0.400으로 낮습니다.

## 원인 분석과 무엇을 바꿨는지

1. **작품 간 임계값 전이가 실패했습니다.** v10 Pig의 누락 점수 최대0.4955가 개발 작품에서 선택한 임계값0.5685보다도 낮아 전부 놓쳤습니다. 정상/누락 중앙값은0.0922/0.1705입니다. 이번에는 작품별 정상10장의 중앙값·분산으로 보정했지만, 높은 오경보 때문에 이것만으로 해결되지 않음을 확인했습니다. 정상 지원 사진이 관찰하지 못한 각도·조명 차이는 남습니다.
2. **작은 오류가 저해상도에서 소실됐습니다.** Pig17건 중7건은24×24 지도에서 오류가4칸 미만이고1건은0칸입니다. 오류 영역 중앙값은24×24에서4칸,96×96에서56칸입니다. 새 모델은96×96 출력과 최대값 풀링 마스크로 작은 정답을 보존했지만, 해상도를 올리는 것만으로 실제 위치 정확도가 좋아지지는 않았습니다.
3. **참조 대응 개선이 실제 오류 신호도 약화했습니다.** 기존SIFT 대응 후 가까운8개 정상 후보를 특징 차이로 재정렬하고,96×96에서±2칸의 작은 이동을 허용했습니다. 실사진460장 중128장의 참조가 바뀌었습니다. Pig의 정상 영역 평균 차이는0.1997→0.1354로약32% 감소했지만, 오류 영역 차이도0.3534→0.2745로약22% 감소했습니다. Scorpion은정상0.2249→0.1760, 오류0.2938→0.2210으로 오류 대비가 더 줄었습니다. 비슷한 주변 부품으로 대응시키면 누락 신호까지 지울 수 있습니다. 이 값은오류 마스크를 사용한 사후 진단이며 참조 선택에는 마스크·오류 정답을 사용하지 않았습니다.
4. **검출 우선 모델 선택과 학습 손실이 위치 학습과 충돌했습니다.** 최초 실행은 F2를 우선하고 어려운 정상 영역의 손실을 강조했습니다. 일부 폴드에서는 위치 IoU가 0인 초기 모델이 선택됐습니다. 후속은 위치 IoU와 Macro-F1을 함께 평가하고, 정상 사진의 여러 크기 특징 차이를 보정한 공간 CNN으로 변경했습니다. 위치 IoU는 0.0753까지 회복했으나 오경보 17건으로 개선에 실패했습니다.
5. **합성 자료를 더 넣은 효과도 제한적입니다.** 후속 조건에서 합성 자료 혼합은 검출 49→68건과 동시에 오경보 17→23건, IoU 0.0753→0.0696이 됐습니다. 렌더링과 실사진의 차이 및 정상 사진 대응 오차가 원인 후보입니다. 혼합 시 실사진 노출량도 75%로 줄었으므로 합성 데이터 자체가 나쁘다는 인과 결론은 내리지 않습니다.

작은 오류는 전체 원본 마스크 면적 0.5% 미만으로 미리 정의했으며 53건입니다.

| 조건 | 작은 누락 검출 | 작은 오류 위치 IoU |
|---|---:|---:|
{small}

위치 정확도 향상과 오경보 감소를 동시에 확보하지 못했으므로 추가 반복 학습만으로 해결된다고 말하지 않습니다.

## 실행·검증

프로젝트 루트에서 기존 GPU 가상환경을 사용합니다. 가중치는 로컬의 공식 ResNet18 파일만 읽고 네트워크로 전송하지 않습니다.

```powershell
.\\.venv-gpu\\Scripts\\python.exe research/correspondence_v11/run.py verify
.\\.venv-gpu\\Scripts\\python.exe research/correspondence_v11/verify_followup.py
# 첫 정상 참조는 기존 기준 시점, 추가 참조는 반복 지정
.\\.venv-gpu\\Scripts\\python.exe research/correspondence_v11/run.py predict photo.jpg --reference normal.jpg --reference normal2.jpg --checkpoint research/correspondence_v11/results/lego/matched96-Pig.pt --support research/correspondence_v11/results/lego/matched96-normal-support.json
.\\.venv-gpu\\Scripts\\python.exe research/correspondence_v11/predict_followup.py photo.jpg --reference normal.jpg --checkpoint research/correspondence_v11/results/followup/conditioned_real-Pig.pt --normalization research/correspondence_v11/results/followup/feature-normalization.json --support research/correspondence_v11/results/followup/conditioned_real-normal-support.json
```

위 예시의 통계는 공개 Pig 연구용입니다. 새 작품에 그대로 적용해 검증됐다고 보면 안 됩니다. 새 작품과 기대 상태에 맞는 정상 사진 10장과 참조 묶음으로 통계를 다시 만들어야 하며, 폴드 자동 선택과 범용 승인은 지원하지 않습니다. 후속 모델도 같습니다. 열지도 좌표는 부품 ID나 수정 방법을 보장하지 않습니다.

학습은 `run.py prepare` → `run.py train`, 후속은 `followup.py`입니다. 이미 완료한 폴더는 덮어쓰지 않으며 새 버전으로 실험해야 합니다. 준비 118.31초, 본 학습·평가 185.86초, 후속 19.77초입니다. 고정된 앞부분 특징을 재사용한 소규모 전이학습이며 대규모 사전학습 시간이 아닙니다.

모델 30개, 점수 770개·양성 위치 마스크 620개 재계산, 실제 사진 CLI 15건, 개발셋 모델 선택 재현, 제외 작품 경로·정상 참조 분리 검사를 통과했습니다. 기존 v8/v10 공유 ZIP 체크섬도 불변입니다. 새 파일의 알려진 로컬 사용자명·프로필·기기명이 일치한 건수는 0건입니다. 개인 자료 학습·개인정보 제출·외부 추적·업로드를 하지 않았습니다. 알려진 문자열 검사이며 모든 유형의 개인정보 탐지를 보장하는 것은 아닙니다.

## 추가 공개 자료 조사와 다음 작업

- [Houdini Lego SDG](https://huggingface.co/datasets/nathankimnguyen412/houdini-lego-sdg): 공개 카드의 합성 부품 검출·분할 12,000장은 부품 위치 사전학습 후보입니다. 이번에는 공개 목록만 확인했고 다운로드·학습 수에 넣지 않았습니다. 조립 정상 기대 상태와 누락 정답은 별도입니다.
- [RoboCap-Origami-500](https://huggingface.co/datasets/BitRobot/RoboCap-Origami-500): 공개 카드상 512회차·84.5GB, **라벨 없음**입니다. 실제 오접기 정답으로 임의 사용하지 않았습니다.
- [Origametry step-by-step](https://huggingface.co/datasets/Origametry/origami-step-by-step-tiny): 합성 기하·다중 시점 자료이며 실제 오접기 라벨은 아닙니다. OrigamiTrace의 개인정보 필수 원본은 계속 제외했습니다. 종이접기 오접기 모델은 여전히 unavailable이며 이번 레고 실험으로 향상됐다고 보고하지 않습니다.

다음 우선순위는 **정확한 정상–오류 대응과 독립 시험**입니다. 작품 선정 전에도 여러 임의 작품의 같은 카메라·같은 위치에서 정상→부품 제거→복구 묶음, 작은 부품 마스크, 가시성 라벨, 배경·조명만 달라진 정상 사진을 준비할 수 있습니다. 작품·실물 제작 회차를 묶어서 분리하고 새 시험 작품은 학습 설계 중 열어보지 않아야 합니다. 종이접기는 정상→실제 잘못 접기→수정 묶음과 사람이 확인한 오류 영역이 필요합니다. 초기 시연 4작품이나 팀 결정을 이번에 확정하지 않았습니다.

공유 묶음에는 코드·선택 가중치·결과·출처와 이용조건만 포함합니다. 원본 사진·특징 캐시·로그·가상환경·중단된 시도는 제외하고 자동 게시하지 않습니다.
'''
    (R.parent/'docs/correspondence-v11.md').write_text(text,encoding='utf-8')
    readme=R.parent/'README.md';s=readme.read_text(encoding='utf-8');marker='## 공개 자료 학습 결과\n';intro='\n**v11 정상 대응·작은 부품 재학습도 완료했지만 교체할 성능 개선을 얻지 못했습니다.** 공개 MAD-Sim 14종 이미지4,826장·마스크1,886개를 추가 확보하고, 선택한896장을 학습 후보로 사용해 GPU 후보30개를 비교했습니다. 최초18개는 비전 잔차 블록까지 미세조정, 후속12개는 정상 보정 특징 위 공간CNN 학습입니다. Pig 검출은 늘었으나 정상도 대부분 오경보여서 v8을 유지합니다. [v11 전체 비교·실행·실패 원인·남은 작업](docs/correspondence-v11.md)에 확보량과 실제 학습 사용량을 구분해 기록했습니다.\n'
    if 'v11 정상 대응·작은 부품 재학습' not in s:s=s.replace(marker,marker+intro)
    readme.write_text(s,encoding='utf-8');print('REPORT WRITTEN',flush=True)
if __name__=='__main__':main()
