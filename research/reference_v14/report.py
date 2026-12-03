import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from common import *

def main():
    out=ROOT/'results';v8=read(R/'recall_v8/results/lego/comparison.json')['arms']['v8_retrained_development_threshold']['full_raw'];v12=read(R/'preservation_v12/results/cycle/metrics.json')['cycle_guard_sim'];v13=read(R/'stability_v13/results/image/metrics.json')['image-ensemble-original'];first=read(out/'classifiers/metrics.json');aligned=read(out/'aligned/metrics.json');matched=read(out/'aligned/matched-metrics.json');primary=first['roi_support-ensemble'];follow=matched['roi_support-ensemble'];seg=read(out/'seg-metrics.json');verify=read(out/'verification.json');tables=[]
    for label,m in [('v8 유지',v8),('v12 기본',v12),('v13 사진 전체 판정',v13),('v14 최초 주 후보',primary),('v14 전경 정렬 후속',aligned['roi_support-ensemble']),('v14 정렬 후속·v13 선택 기준',follow)]:tables.append(f"| {label} | {m['hits']}/124 | {m['false_alarms']}/30 | {m['macro_f1']:.4f} | {m['category_mean_auc']:.4f} |")
    per=[]
    for cat,m in follow['by_category'].items():
        old=v13['by_category'][cat];p=primary['by_category'][cat];per.append(f"| {cat} | {old['hits']}/{m['missing']} · {old['false_alarms']}/5 | {p['hits']}/{m['missing']} · {p['false_alarms']}/5 | {m['hits']}/{m['missing']} · {m['false_alarms']}/5 | {m['category_mean_auc']:.4f} |")
    ablation=[]
    for task,name in [('classifiers','원래 정렬'),('aligned','전경 정렬')]:
        for file,policy in [('metrics.json','검출 우선'),('normal90-metrics.json','정상90% 경계'),('matched-metrics.json','v13 선택 기준')]:
            m=read(out/task/file)
            for route,v in m.items():
                if not route.endswith('ensemble'):continue
                ablation.append(f"| {name} / {route.removesuffix('-ensemble')} | {policy} | {v['hits']}/124 | {v['false_alarms']}/30 | {v['by_category']['Pig']['hits']}/17 · {v['by_category']['Pig']['false_alarms']}/5 | {v['by_category']['Elephant']['hits']}/18 · {v['by_category']['Elephant']['false_alarms']}/5 |")
    text='''# Pig·Elephant 정상 오경보 분석과 공개 자료 GPU 학습 v14

2026-11-28. **전체 오경보를 줄이는 후속 후보는 얻었지만, Pig·Elephant의 누락 검출을 유지하는 목표는 달성하지 못했습니다. 기존 v8 연구 모델을 유지합니다.** 이번 실험은 시연 작품을 정하지 않고 공개 자료만 사용했습니다. 자동 승인·Unity·AR·서버 경로는 변경하지 않았습니다.

## 핵심 결과

- v13과 같은 선택 기준을 적용한 후속은 누락59/124건·정상 오경보5/30건입니다. v13의61건·13건 대비 전체 검출은2건 줄고 오경보는8건 줄었습니다.
- 그러나 Pig는17/17건·5/5건→6/17건·0/5건, Elephant는15/18건·5/5건→3/18건·0/5건입니다. **오경보0건만 강조하면 중요한 검출 손실을 숨기게 됩니다.** 정상은 각각5장뿐이며 새로운 촬영 시험도 아닙니다.
- 처음 지정한 주 후보는95/124건·16/30건으로, 검출을 우선하면 오경보가 늘었습니다. 후속을 처음부터 주 후보였던 것처럼 바꾸지 않았습니다. 전경 정렬과 선택 기준 비교는 첫 결과를 확인한 뒤 설계한 탐색입니다.
- 새 공개 합성 사진1,000장·부품 인스턴스2,981개를 확보하고 부품/배경 분리 신경망을 실제 GPU 미세조정했습니다. 이 자료는 누락 오류 정답이 아니며, 실조립 오류 학습은 기존 공개 MAD 정답을 사용했습니다.

## 직접 확인한 원인

**정상 사진과 참조의 보이는 면·회전·배경이 달랐습니다.** `previews/Pig-normal-reference.png`, `Elephant-normal-reference.png`는 정상5장 각각의 원본·참조·정렬·RGB차이를 나란히 기록한 진단 그림입니다. 대리석 배경의 무늬까지 큰 차이로 남았고, 2D정렬로 실제3D시점 차이를 제거하지 못했습니다. Elephant 정상5장 중4장은 기존 정렬 실패였습니다. 이4장은 실제 추론에서 이미 재촬영 대상이므로, 전체 원점수 표의5건 오경보를 앱의5건 확정 오류 통보로 해석하면 안 됩니다.

**정상 지원 사진 자체의 점수도 높았습니다.** Pig 정상10장의 v13 점수는 약0.745~0.889인데 판정 경계는0.488이었습니다. Elephant 정상10장은 한 장0.509를 제외하면 약0.829~0.959이고 경계는0.758이었습니다. 절대 차이 특징이 작품별 차이를 오류 점수로 끌어올리고, 다른 작품에서 고른 경계가 이를 반영하지 못하는 현상을 확인했습니다. `results/v13-error-audit.json`에 절대/상대 특징의 로짓 기여도도 있습니다. 이것만으로 모든 원인의 독립적인 인과효과를 증명한 것은 아닙니다.

**점수 순위와 운영 경계를 구분해야 했습니다.** 처음 부품 영역+정상 지원 학습을 적용하면 Pig AUC는 v13의0.4353→0.8824로 좋아졌지만, 경고 경계가 낮아 정상5장 모두 경고했습니다. 정상90% 분위수로 경계를 올리면 오경보는 줄지만 누락을 많이 놓쳤습니다. 전경 정렬까지 적용한 후속의 v13정책 결과는 Pig AUC0.8118·Elephant0.7000입니다. 모든 변경이 단조롭게 좋아진 것은 아닙니다.

## 공개 자료를 추가로 찾고 사용한 범위

[Houdini Lego SDG](https://huggingface.co/datasets/nathankimnguyen412/houdini-lego-sdg)의 v2를 새로 받았습니다. 공개 카드의 CC BY4.0 자료이며 여러 배경/방해물이 있는 합성 부품 사진입니다.1,000PNG는307,628,894바이트이고 COCO폴리곤2,981개를 부품 영역 정답으로 합쳤습니다. 익명 HTTP로 받았으며 계정·개인정보·인증정보는 제출하지 않았습니다.800장은 학습,100장은 개발,100장은 시험으로 고정 분리했습니다.1,000장을 모두 학습했다고 표현하지 않습니다.

[MAD 공식 자료](https://github.com/EricLee0224/PAD)는 기존 검증된 실사진460장을 사용했습니다. 정상 참조/지원 사진을 포함한 수이며, 실제 경사 학습 자료는 fold별로 다릅니다. 평가 작품과 개발 작품의 정상·오류 사진 모두 해당 누락 판정층의 경사 학습에서 제외했습니다. 새 foreground 모델도 MAD를 학습하지 않았습니다. 작품별 정상10장과 정상 참조는 추론 지원 자료로만 사용합니다.

[PIXIE](https://github.com/ZEISS/PIXIE-dataset)는 레고 정상·오조립과3D정상 모델을 제공하는 추가 평가 후보로 확인했습니다. 하지만 공식 프로토콜은 test-only이며 현재 정상사진 지원 방식과 다른3D기준 입력을 요구합니다. 학습에 섞거나 이번에 평가했다고 하지 않았습니다. IndustReal 확장, Assembly101 공개 이전 현황, 종이접기 형태 자료도 확인했으며 실제 사용 여부는 `source-review.json`에 구분했습니다. 종이접기 오접기 모델은 이번에 학습하지 않았습니다.

## 실제 학습과 변경

1. **부품·배경 분리 모델:** ImageNet ResNet18의 stem/layer1~3과 분리 decoder 총2,824,929파라미터를 학습했습니다. 이전 고정 특징 위 작은 판정층만 학습한 회차와 달리, 이번 모델은 포함된 비전 인코더 가중치도 실제로 바뀌었습니다.18epoch,256픽셀,AdamW,encoder학습률1e-4/decoder1e-3,가중BCE+Dice를 사용했습니다. 개발IoU로17epoch를 선택한 뒤 합성 시험IoU0.8479를 계산했습니다. **합성 부품 영역 분리 정확도이며 실사진 누락 검출률이나 실사진 foreground IoU가 아닙니다.**
2. **누락 자리를 남기는 영역:** 검사 사진의 부품 영역과 정상 참조의 예상 부품 영역을 합집합으로 사용하고5픽셀 확장했습니다. 검사 사진만 잘라 없는 부품의 자리까지 배경으로 없애지 않도록 했습니다. GT누락 마스크는 영역을 만들거나 참조를 고르는 데 사용하지 않았습니다. 사후 진단에서 초기 영역이 포함한 오류 픽셀은 Pig95.9%, Elephant91.6%였습니다. 완전한 보존은 아니며 실제 물체 전체 영역 정답도 없습니다.
3. **작품별 정상 중심화:** 절대 차이 특징 가지를 제거하고 같은 작품의 정상 지원 자료를 기준으로 평균/변동을 보정했습니다. 전체 영역과 부품 영역, 부품-배경 차이를 비교했습니다. `roi_support`는 학습 작품의 정상 지원 사진도 하나씩 빼고 계산한 정상 사례로 추가했고, 개발 경계 계산에도 같은 leave-one-out 원칙을 적용했습니다.
4. **전경 안의 정상 대응:** 기존과 같은 정상 후보 목록 안에서 학습된 부품 영역의 SIFT특징점을 사용했습니다. 정상/오류 정답이나 최소 잔차로 참조를 고르지 않고 정렬 품질과 전경 겹침으로 선택했습니다. 실패하면 기존 참조/정렬로 돌아갑니다. 전체460장의 정렬 성공은409→418장이지만 Elephant 시험 정상은1/5→2/5에 그쳤습니다. v12의 의심 위치를 움직이지 않는 국소 대응 규칙은 그대로입니다. 실제3D부품 대응을 복원한 것은 아닙니다.
5. **GPU 누락 판정층:** 전체영역55파라미터 또는 부품영역110파라미터 로지스틱층에 작품별 정상/누락 순위 손실과L2를 적용했습니다. 세 초기값·세 규제강도·여섯 작품 제외 fold를 비교했습니다. 초기162개와 정렬 후속54개, 분리 모델1개로 총217개 체크포인트입니다. 이 판정층의 입력 ResNet18 잔차 특징은 고정이며, 별도 foreground encoder만 미세조정했습니다.

각 단계의 모델·경계는 해당 개발 작품으로만 고르고 그 단계의 평가 작품 계산 전에 잠갔습니다. 처음 기준은 개발 누락 재현율70%이상을 우선해 오경보를 최소화하는 방식이었습니다. 이후 정상90% 경계와 v13의 개발AUC/BCE 모델 선택·FPR20%이하 F1 경계 선택을 분리 비교했습니다. 정상90% 보정은10장의 leave-one-out 정상 점수를 사용하며, 이때 개발 재현율70%를 만족하지 못한 경우도 그대로 기록했습니다.

후속 v13정책의 세 초기값은154장의 판정이 같았으며 점수 표준편차 평균은 약2.26e-7입니다. **foreground 신경망 초기값은 한 번만 학습했으므로 전체 파이프라인의 초기값 안정성을 세 번 검증한 것은 아닙니다.** 가중치와 결과를 실제로 재사용한 평균이며 반복 시험을 독립 데이터로 세지 않았습니다.

## 전체 비교

누락124장·정상30장의 전체 원점수 비교입니다. 정렬 실패는 실제 추론에서는 판정null·재촬영입니다.

| 모델 | 누락 검출 | 정상 오경보 | Macro-F1 | 작품별 평균 AUC |
|---|---:|---:|---:|---:|
MAIN_TABLE

후속 v13정책에서 정렬 성공 부분133장은 누락54/109건·오경보4/24건입니다. 실패21장을 정상 정답으로 세지 않았습니다. 초기와 후속의 성공 집합이 달라 성공 부분만의 수치를 동일 집합 비교로 해석하면 안 됩니다.

## Pig·Elephant와 다른 작품

각 셀은 `누락 검출 · 정상 오경보`입니다.

| 작품 | v13 | v14 최초 주 후보 | v14 정렬 후속·v13정책 | 후속 AUC |
|---|---:|---:|---:|---:|
PER_TABLE

Pig의 과거 비교는 v8 4/17건·0/5건, v12 9/17건·1/5건입니다. Elephant는 v8 9/18건·0/5건, v12 6/18건·5/5건입니다. 후속이 v8보다 Pig 검출은2건 늘었지만 Elephant는6건 줄었습니다. 작품마다 유리한 버전을 골라 합친 결과를 만들지 않았습니다.

모든 평균 후보와 운영 기준을 아래에 남깁니다. 낮은 오경보가 실제 구별 개선인지, 단순히 경고를 줄인 것인지 검출과 함께 읽어야 합니다.

| 입력 / 학습 | 운영 기준 | 전체 검출 | 전체 오경보 | Pig | Elephant |
|---|---|---:|---:|---:|---:|
ABLATION_TABLE

이번 새CLI는 사진 전체 판정만 출력하고 `research_locations=[]`입니다. 비교JSON에 남아 있는 `iou`는 이전 v13의 고정 위치 지도를 참조한 값이며 새v14 위치 추론 성능이 아닙니다. 부품ID·검증된 수정 위치·수정 순서를 새로 완성했다고 주장하지 않습니다.

## 실행·검증·개인정보

프로젝트 루트의 기존 GPU환경을 사용합니다. 첫 `--reference`에는 기존 전역 참조를, 정렬 후속에는 같은 후보 목록의 추가 정상사진도 지정합니다. 공개 Pig 지원 통계를 새로운 작품에 그대로 쓸 수 있는 것은 아닙니다.

```powershell
.\\.venv-gpu\\Scripts\\python.exe research/reference_v14/verify.py
# 처음 지정한 주 후보
.\\.venv-gpu\\Scripts\\python.exe research/reference_v14/predict.py photo.jpg --reference normal.jpg --work Pig
# 탐색 후속 비교; normal2.jpg 등은 해당 작품의 추가 정상 후보
.\\.venv-gpu\\Scripts\\python.exe research/reference_v14/predict.py photo.jpg --reference normal.jpg --reference normal2.jpg --work Pig --experiment aligned --policy matched
```

재현 순서는 `fetch_sdg.py`→`train_seg.py`→`prepare.py`→`train.py`→`prepare_aligned.py`→`train_aligned.py`→`normal_control.py`→`matched_policy.py`→`runtime.py`→`verify.py`입니다. 완료된 학습·선택은 덮어쓰기를 거부하므로 새 실험 버전에서 실행해야 합니다. 원본 공개 자료와 이전v12특징 캐시가 필요합니다. 공유ZIP은 추론용 코드·가중치·결과·이용조건을 포함하고, 원본·특징 캐시·가상환경은 포함하지 않습니다.

검증은217개 모델의 실제 가중치 변경과 학습 제외 작품 확인, SCORE_COUNT개 점수 재계산, 합성 시험 마스크IoU 재계산, 실제 사진 CLI CLI_COUNT건, 개발 모델/임계값 선택 재현을 포함합니다. v8·v12·v13 공유ZIP 해시도 그대로입니다. 실제 출력은 `source=actual_model_inference`, `status=uncertain`, `can_advance=false`이며 정렬 실패는 `missing_candidate=null`입니다.

개인 사진 학습·계정 제출·외부 추적·업로드는 하지 않았습니다. 알려진 로컬 사용자명·프로필·컴퓨터명 문자열 검사에서 일치0건입니다. 모든 유형의 개인정보 탐지 보장은 아닙니다. 원본 다운로드와 진단 사진은 공유ZIP 및git기본추적에서 제외했습니다. 공개 자료 출처·변경 내용·조건은 `ATTRIBUTION.md`에 있습니다. MAD의CC BY-NC-SA4.0 조건과 SDG의CC BY4.0 조건을 구분해 유지합니다.

## 한계와 다음 데이터의 우선순위

같은154장 시험을 여러 버전에서 반복 사용했고 이번 후속 설계도 첫 결과의 영향을 받았습니다. v8은 제외 작품의 정상 사진을 경사 학습에 사용했던 과거 조건이므로 완전히 같은 조건의 비교가 아닙니다. 새 합성 자료 분할 역시 같은 생성기/배경 분포를 공유할 수 있어 실환경 일반화 증거로 사용할 수 없습니다.

다음 데이터는 단순 부품 사진 수보다 **같은 시점의 정상→실제 부품 제거→복구**, **부품을 제거하지 않은 시점·조명·배경 변화**, **가림으로 관찰할 수 없는 경우**의 구분이 중요합니다. 형태가 다양한 공개 부품 분리 자료는 보조 학습에는 사용할 수 있지만 그 자체가 누락 정답을 늘려주지는 않습니다. PIXIE 같은 독립 자료는 학습에 소모하지 않고 정상3D기준 입력을 연결한 뒤 별도로 평가하는 편이 적합합니다. 직접 촬영 형식은 기존 `docs/target-error-capture.md`, `docs/capture-plan.md`를 유지하며 익명 작품/회차ID와 누락 위치·가시성을 기록하고 촬영 회차 단위로 분리합니다. 시연 작품 선정은 여전히 미정입니다.
'''
    for k,v in {'MAIN_TABLE':'\n'.join(tables),'PER_TABLE':'\n'.join(per),'ABLATION_TABLE':'\n'.join(ablation),'SCORE_COUNT':str(verify['scores']),'CLI_COUNT':str(verify['photo_cli'])}.items():text=text.replace(k,v)
    (R.parent/'docs/reference-v14.md').write_text(text,encoding='utf-8');p=R.parent/'README.md';s=p.read_text(encoding='utf-8');intro='**v14는 공개 합성 사진1,000장을 새로 확보해 부품/배경 분리 인코더를 GPU 미세조정했습니다.** 정상 중심화·전경 정렬·누락 판정층을 비교한 후속은59/124건 검출·오경보5/30건(v13:61건·13건)이지만, Pig6/17건·Elephant3/18건으로 검출 유지 목표는 미달입니다. 처음 지정한 주 후보와 실패 설정도 보존했고 v8을 교체하지 않았습니다. [v14 원인·전체 비교·실행·공개 자료·개인정보 검사](docs/reference-v14.md)를 참고하세요.\n\n'
    if '**v14는 공개 합성' not in s:s=s.replace('**v13 최종 판정 안정화',intro+'**v13 최종 판정 안정화');p.write_text(s,encoding='utf-8')
    dump(out/'promotion-decision.json',{'promoted':False,'retained':'v8 research baseline','preregistered_primary':'classifiers/roi_support-ensemble original','exploratory_comparison':'aligned/roi_support-ensemble matched','reason':'Overall false alarms reduced but Pig/Elephant missing recall not retained. No best-per-category selection or automatic approval. Reused historical test only.','can_advance':False});print('v14 report and README updated',flush=True)
if __name__=='__main__':main()
