"""Report both regression and targeted adaptation without mixing evaluation tasks."""
from common import *
from decision import aggregate

def table_row(name,m):return f"| {name} | {m['hits']}/{m['missing']} | {m['false_alarms']}/{m['normal']} | {m['macro_f1']:.4f} | {m['category_mean_auc']:.4f} |"

def main():
    out=ROOT/'results/lego';d=read(out/'comparison.json');a=read(ROOT/'results/adaptation/comparison.json');f=read(out/'fusion.json');v=read(ROOT/'verification.json');diagnosis=read(ROOT/'diagnosis.json');folds=read(out/'folds.json');prepared=read(out/'prepared.json');per=[]
    for c in sorted({r['category'] for r in d['v8_rows']}):
        row={'category':c,'v8':aggregate([r for r in d['v8_rows'] if r['category']==c])}
        for arm,rs in d['rows'].items():row[arm]=aggregate([r for r in rs if r['category']==c])
        per.append(row)
    dump(out/'per-category.json',per)
    general='\n'.join([table_row('v8 기존',d['baseline_v8']),table_row('v9 비전 block 고정 대조군',d['arms']['frozen_layer3']['full_raw']),table_row('v9 비전 block 미세조정',d['arms']['finetuned_layer3']['full_raw']),table_row('개발 기준 보조 결합: 모두 v8 유지',f['full_raw'])])
    cats='\n'.join(f"| {r['category']} | {r['v8']['hits']} / {r['v8']['false_alarms']} | {r['frozen_layer3']['hits']} / {r['frozen_layer3']['false_alarms']} | {r['finetuned_layer3']['hits']} / {r['finetuned_layer3']['false_alarms']} |" for r in per)
    adaptation='\n'.join([table_row('v8: Scorpion 오류 미학습',a['v8_same_scorpion']),table_row('Scorpion 오류 일부 학습 후 구간별 제외 평가',a['scorpion'])])
    tf=next(x for x in folds if x['arm']=='finetuned_layer3');sc=next(x for x in per if x['category']=='Scorpion')
    text=f'''# Scorpion 가림·참조 대응 분석과 CNN 미세조정 v9

2026-11-28. **이번에는 ResNet18의 중간 합성곱 블록까지 실제 GPU 미세조정했다. Scorpion 검출은 오류 미학습 조건에서2→5/23건으로 늘었지만 다른 작품군이 악화돼 v8을 교체하지 않는다. 추가로 공개 Scorpion 오류 일부를 학습하는 별도 적응 실험은8/23건·정상 오경보1/5건이었다. 두 실험의 학습 조건은 다르다.** 실제 시연 작품은 미정이고 서버·Unity·APK를 교체하지 않았다.

## Scorpion 미검출 원인

기존 v8 Scorpion 시험28장(실제 누락23·정상5)을 점검했다. 누락23장 중6장은 기존 정렬이 실패했다.22장은 누락 정답 영역이 중앙80% crop 안에 전부 있었고 나머지1장은 약85%가 들어 있었다. 따라서 대부분을 단순 화면 잘림으로 설명할 수 없다.

기존 SIFT는 중앙에서 색이 진하거나 어두운 부분을 우선했다. 흰 부품의 밝은 면은 제외되고 배경의 진한 무늬에 특징점이 많이 생기는 사례를 관찰했다. 정렬 성공으로 표시된 사진에서도 원근·깊이·부품 방향 차이가 남았다. 예를 들어 Missing11.jpg는 같은 축으로 변환한 정상 사진의 입체 부품이 검사 사진과 완전히 겹치지 않았다. Missing7.jpg는 참조의 방향 차이가 크고 두 방식 모두 정렬을 거부했다. Missing22.jpg는 정상의 흰 끝 부품이 검사 사진에서는 빠져 있지만 전체 몸통과 배경 차이가 다른 신호를 만든다.

밝은 흰색/유색 연결 영역을 포함한 특징점과 정상 참조 최대3장을 비교하도록 구현했다. 그러나 이 마스크는 물체 분할 정답이 아니다. 배경의 밝은 무늬가 포함되고 어두운 부품 일부는 빠질 수 있다. **새 정렬의 시험 통과는131→111/154장, Scorpion은22→19/28장으로 줄었다.** 이를 개선된 실제 자세 정확도로 주장하지 않는다. 정렬 통과 수와 3D 대응 정확도는 다른 개념이다.

가림·반복되는 둥근 연결부·시점 차이가 사진에서 관찰되지만, 자료에 부품별 가림/가시성·3D 자세 정답이 없다. 가림이 미검출의 몇%를 설명한다고 단정할 수 없다. 여러 참조의 평균/분산은 불일치의 대용 신호이며 실제 가림 라벨이 아니다. 사진 검사용 그림은 `research/visibility_v9/cache/scorpion-diagnostic.png`, `foreground-review.png`, `reference-review.png`에 저장했으며 원본 미디어를 포함하므로 보관 ZIP에서 제외했다.

## 실제 심층학습 범위

이전 v8은 고정 비전 특징 위의 약993개 파라미터 판정층을 학습했다. 이번에는 ResNet18 stem/layer1/layer2는 고정하고, **layer3의 두 residual block과 공간 비교층·사진 판정층을 함께 학습**했다. 미세조정 실험군의 학습 파라미터는 **{tf['proof']['trainable_parameters']:,}개**다. 초기 특징을 cache로 재사용하지만 layer3의 합성곱 가중치에는 실제 gradient가 흐르고 값이 바뀐다. 전체 대형 모델을 처음부터 학습한 작업은 아니다.

사진과 정렬된 정상 참조의 layer3 차이, 초기 공간 특징 차이, 작은 이웃 범위의 대응 점수, 유효 영역을 비교한다. 최대3개 참조에서 평균/분산을 결합하고 오류 마스크 손실과 사진 단위 BCE를 함께 학습한다. 동일 위치에서 완전히 일치하지 않는 정도를 허용하되 임의의 먼 부품으로 대응시키지는 않는다. BN running 통계는 고정했다.

비전 block 고정/미세조정 두 실험군×6fold×20epoch를 실행했고, 추가 Scorpion 적응3fold×20epoch도 실행했다. 총15개 CNN 후보 중9개는 비전 block을 미세조정했고6개는 고정 대조군이다. 원자료/특징 준비 약{prepared['seconds']:.1f}초, 일반 실험 학습·평가 약{d['seconds']:.1f}초, 적응 실험 준비·학습·평가 약{a['seconds']:.1f}초였다. 고정 초기 특징을 재사용하므로 원본 픽셀에서 전 모델을 매번 계산하는 것보다 빠르다. 실제 CUDA 가중치 변경과 고정 블록 보존을 검증했다.

기존 공개 MAD-Real460장과 마스크를 사용했고 새 다운로드·개인 사진·합성 오류 정답을 추가하지 않았다. 동일하게 뒤집은 특징/참조/마스크는 학습 증강이며 새 실제 오류 사진으로 세지 않았다.

## 오류 미학습 작품군 일반화: v8과 같은 조건

기존6fold의 학습/개발/시험 목록을 유지했다. 각 시험 작품군의 오류 사진은 학습에 넣지 않았다. 정상 fit 지원 자료는 이전과 같이 허용한다. 개발 자료에서 정상 오경보20% 이하로 F2를 선택했고,12개 checkpoint·기준을 잠근 뒤 시험했다.

전체154장의 원시 연구 비교다. 정렬 실패도 identity fallback으로 점수를 계산했으며 실제 추론에서 통과한154장이라는 뜻은 아니다.

| 모델 | 누락 검출 | 정상 오경보 | Macro-F1 | 작품군 평균 AUROC |
|---|---:|---:|---:|---:|
{general}

| 작품군 | v8 검출 / 오경보 | v9 고정 검출 / 오경보 | v9 미세조정 검출 / 오경보 |
|---|---:|---:|---:|
{cats}

Scorpion은2→5건으로 늘었지만 오경보0→1건이 됐다. Bird는17→0건, Elephant9→3건, Pig4→0건으로 떨어졌고 다른 범주의 오경보도 늘었다. **다른 작품군의 성능이 유지됐다고 말할 수 없다.** 미세조정 자체는 같은 새 구조의 고정 대조군보다 검출이 늘었지만, 전체 방법은 v8을 능가하지 못했다.

위치 지표도 v8 평균IoU0.1299에서 고정 대조군{d['arms']['frozen_layer3']['mean_missing_iou']:.4f}, 미세조정{d['arms']['finetuned_layer3']['mean_missing_iou']:.4f}로 하락했다. 새 CNN의 위치 지도를 실제 교정 안내로 채택하지 않는다. 새 정렬 통과111장만 공통 비교해도 미세조정은33/91건·오경보7/20건, 같은 사진의 v8은37/91건·4/20건이었다. 실패 사진을 빼서 우수하다고 주장하지 않는다. 두 방식 모두 정렬된99장 비교도 `comparison.json`에 기록했다.

이후 v8을 보존하는 보조 결합도 검사했다. v8/새 모델의 임계값 중심 logit을0/.25/.5 비율로 결합하고, 개발 F2가 엄격히 좋아지며 오경보가 늘지 않을 때만 새 모델을 허용했다. **여섯 작품군 모두 비율0이 선택돼 v8이 유지됐다.** 이 후속 분석은 이미 일반 시험을 본 뒤 설계했으므로 독립적인 새 검증으로 부르지 않는다. 선택 자체에는 개발 자료만 사용했고 전체 후속 결과도 보존했다.

## 공개 Scorpion 오류 일부를 학습한 별도 적응

일반화 실험이 실패해 알려진 공개 범주의 오류 예를 사용하는 추가 실험을 했다. 이것은 초기 프로젝트 작품을 Scorpion으로 결정한 것이 아니다.

Missing 파일번호0~7/8~15/16~22를 세 구간으로, 정상 test0~1/2~3/4도 세 구간으로 나눴다. 각 모델은 한 구간의 누락7~8장과 기존 source 자료로 학습하고, 다른 구간+정상 보정10장으로 개발하고, 남은 구간을 시험했다. 모든 사진은 자신을 학습·개발에 넣지 않은 모델로 한 번씩 평가했다. 기존 v9 Scorpion checkpoint는 Scorpion 오류를 학습하지 않았으므로 초기 가중치에도 해당 오류 학습 누출은 없다.

단, 파일번호 구간은 시점 구간의 대용이다. 독립 실물 제작 회차라는 증거가 없고 같은 조립체/오류의 다른 시점일 수 있다. 이미 반복해서 분석한 자료이기도 하다. 새 오류 종류나 새 실제 작품에 일반화하는 성능으로 해석하지 않는다. 실제 sampler는 학습 구간의 오류와 기존 fit 정상 사진을 사용했으며, 그 구간의 test 정상1~2장은 배치에서 사용하지 않았다. `execution-notes.json`과 실제 `fit_paths`가 이를 기록한다.

정상 대응은 원래 v8 참조를 첫 기준으로 고정하고 새 방식에서 통과한 서로 다른 참조를 최대2장 보조로 붙였다. 운영 정렬 기준은 기존 v8 기준을 유지한다. 과도하게 밝은 영역에만 의존하면서 기존 참조를 잃는 문제를 줄이기 위한 변경이다.

| Scorpion 평가28장 | 누락 검출 | 정상 오경보 | Macro-F1 | AUROC |
|---|---:|---:|---:|---:|
{adaptation}

**8/23건은 Scorpion 오류를 일부 학습한 조건이며, v8과 동일한 오류 미학습 조건의 성능 향상으로 섞어 쓰면 안 된다.** 정렬 통과22장에서는 검출2→7/17건, 정상 오경보0→1/5건이었다. 누락6장의 정렬 실패는 기본 추론에서 재촬영 보류다. 전체23장 원시 비교에는 그중1건의 fallback 검출이 포함된다. 아직 누락15/23건을 놓쳤다.

나머지 다섯 작품군은 v8을 그대로 보존했다. 적응 OOF 결과와 나머지 v8 결과를 가상으로 합하면50/124건·오경보5/30건이지만, **서로 다른 평가 조건의 모델들을 합친 참고 수치이지 단일 배포 모델의 성능이 아니다.** 새 적응 모델의 Scorpion dense IoU도{a['new_scorpion_dense_iou']:.4f}에 그쳐 기존 위치 모델을 교체하지 않았다. 세 적응 checkpoint는 연구용으로 보관한다.

## 실행 방법과 검증

프로젝트 루트에서 GPU 환경을 사용한다. 기존 프로젝트 전용 OpenCV/NumPy를 재사용하며 새 환경에서는 `requirements-pose.txt`와 GPU PyTorch 환경을 해당 프로젝트 안에 마련한다.

```powershell
# 일반 실험 모델: reference 옵션을 최대3번 지정
.\\.venv-gpu\\Scripts\\python.exe research/visibility_v9/run.py predict photo.jpg --reference normal1.jpg --reference normal2.jpg --category Scorpion
# 고정 비전 block 대조군
.\\.venv-gpu\\Scripts\\python.exe research/visibility_v9/run.py predict photo.jpg --reference normal1.jpg --category Scorpion --arm frozen_layer3
# 알려진 공개 Scorpion의 구간 제외 적응 연구 모델
# 첫 참조는 원래 v8 정상 기준, 나머지는 보조 참조. fold는 연구 split의0/1/2 중 하나
.\\.venv-gpu\\Scripts\\python.exe research/visibility_v9/run.py predict_adaptation photo.jpg --reference anchor.jpg --reference extra.jpg --fold 0
# 공개 원자료/이전 모델/cache가 있는 전체 프로젝트에서 재현 검증
.\\.venv-gpu\\Scripts\\python.exe research/visibility_v9/run.py verify
```

파일 이름은 사용자가 준비할 입력 예시다. 임의 작품에 Scorpion 이름을 붙인다고 검증된 판정이 되는 것은 아니다. 원실험의 일반 참조는 정상 후보8장 중 선택했다. CLI는 지정한 정상 사진으로 비교하므로 사진/수/순서가 달라지면 점수도 달라진다. 적응 fold를 실제 앱이 자동 선택하는 기능은 없다. 배포용 단일 모델로 훈련한 것이 아니며 `source=model`, `status=uncertain`, `can_advance=false`를 유지한다. 정렬 실패는 `source=unavailable`, `status=needs_retake`, `score=null`이다. `--research-fallback`은 원시 비교용 옵션이며 승인이 아니다.

학습은 `run.py prepare`, `train`, `fusion`, `adapt` 순이며 기존 준비/학습 결과가 있으면 덮어쓰기를 거부한다. 별도 버전으로 새 실험을 구성해야 한다. 원자료·이전 fold·encoder·v8모델이 필요하다. 이 회차 학습은 종료했다.

검증: CNN 점수{v['saved_score_replays']}건, 위치IoU{v['mask_iou_replays']}건, 참조 정렬154건, 적응 OOF28건, 일반 CLI{v['cli_cases']}건/실패 보류{v['new_registration_failure_gates']}건, 적응 CLI{v['adaptation_cli_cases']}건/실패 보류{v['adaptation_failure_gates']}건,15모델의 분할/가중치/임계값 재현과 기존 v8 보존을 확인했다. 모든 결과는 `verification.json`, `results/lego/comparison.json`, `results/adaptation/comparison.json`에 있다.

## 남은 자료와 개인정보

오류가 보이는 정상 참조를 찾지 못하거나 배경/반복 부품으로 잘못 대응하는 문제는 충분히 해결되지 않았다. 공개 자료만으로 실제 부품 가시성 정답을 만들 수는 없다. 다음 자료는 같은 카메라 위치의 정상→부품 제거→복구 묶음, 제거 부품ID/마스크, 가려진 정상과 진짜 누락의 구분, 여러 물리적 조립 회차가 필요하다. 최소 꼬리 끝·다리·몸통처럼 서로 다른 누락 유형과 정면/좌우/위쪽의 가시성을 따로 기록해야 한다. 회차별 분리가 가능한 데이터 없이 시점 사진 수만 늘린 성능은 과대평가될 수 있다. [직접 촬영 계획](target-error-capture.md)을 적용할 수 있다.

개인 사진·문서·사용자 계정·EXIF를 학습이나 체크포인트에 넣지 않았다. 외부 추적·개인정보 제출·업로드 없이 로컬 GPU를 사용했다. 알려진 로컬 식별자 검출0건이다. 원본 미디어·진단 그림·cache·로그·환경·자격증명·Git 이력을 제외한 코드/모델/숫자 결과/라이선스만 `dist/visibility-v9-release.zip`으로 묶는다. 전체 프로젝트 폴더를 공개 가능하다고 표시하지 않는다.

출처는 [MAD-Real 공식 저장소](https://github.com/EricLee0224/PAD), 데이터 이용조건CC BY-NC-SA4.0이다. 고정 특징 추출과 합성곱층 미세조정의 구분은 [PyTorch 전이학습 문서](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)를 참고했다. 실제 실험 코드는 별도 구현이며 원 논문의 3D pose/NeRF 시스템을 재현한 것이 아니다. TorchVision/OpenCV 고지를 함께 보관한다.
'''
    (R.parent/'docs/visibility-v9.md').write_text(text,encoding='utf-8');print('report written',flush=True)
if __name__=='__main__':main()
