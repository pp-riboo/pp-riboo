import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from crossfit import *

def main():
    out=ROOT/'results';v8data=read(R/'recall_v8/results/lego/comparison.json');v8=v8data['arms']['v8_retrained_development_threshold']['full_raw'];v8['by_category']={cat:aggregate([r for r in v8data['rows']['v8_retrained_development_threshold'] if r['category']==cat]) for cat in ['Bird','Elephant','Parrot','Pig','Scorpion','Unicorn']};v13=read(R/'stability_v13/results/image/metrics.json')['image-ensemble-original'];v14=read(R/'reference_v14/results/aligned/matched-metrics.json')['roi_support-ensemble'];control=read(out/'control/metrics.json')['ensemble'];new=read(out/'expanded/metrics.json')['ensemble'];seg=read(out/'seg-metrics.json');verify=read(out/'verification.json');acq=read(ROOT/'acquisition.json');var=read(out/'expanded/variance.json');region=read(out/'region-audit.json')['by_category'];oldregion=read(R/'reference_v14/results/region-audit.json')['by_category'];versions=[('v8',v8),('v13',v13),('v14',v14),('v15 판정 방식만 변경',control),('v15 추가 이미지+판정 변경',new)];summary={name:m for name,m in versions};dump(out/'comparison.json',summary)
    follow=read(out/'recall/metrics.json')['ensemble'];summary['v15 탐색 F2 정책']=follow;dump(out/'comparison.json',summary)
    tables='\n'.join(f"| {name} | {m['hits']}/124 | {m['false_alarms']}/30 | {m['macro_f1']:.4f} | {m['category_mean_auc']:.4f} |" for name,m in versions)
    per='\n'.join('| '+cat+' | '+' | '.join(f"{m['by_category'][cat]['hits']}/{m['by_category'][cat]['missing']} · {m['by_category'][cat]['false_alarms']}/5" for _,m in versions)+' |' for cat in v8['by_category'])
    covered='\n'.join(f"| {cat} | {oldregion[cat]['aligned_union_error_coverage']:.1%} → {region[cat]['aligned_union_error_coverage']:.1%} | {oldregion[cat]['normal_new_alignment_success']}/5 → {region[cat]['normal_new_alignment_success']}/5 | {oldregion[cat]['missing_new_alignment_success']}/{new['by_category'][cat]['missing']} → {region[cat]['missing_new_alignment_success']}/{new['by_category'][cat]['missing']} |" for cat in ['Pig','Elephant'])
    passes=new['hits']>v14['hits'] and new['false_alarms']<=v14['false_alarms'] and all(new['by_category'][cat]['hits']>v14['by_category'][cat]['hits'] and new['by_category'][cat]['false_alarms']<=v14['by_category'][cat]['false_alarms'] for cat in ['Pig','Elephant'])
    outcome='이번 재사용 평가에서 누락 검출 증가와 오경보 억제를 동시에 충족하지 못했습니다.'
    if passes:outcome='이번 재사용 평가에서는 v14보다 Pig·Elephant 검출을 늘리고 오경보를 유지하거나 줄였습니다. 독립 평가로 확인한 일반화 성능은 아닙니다.'
    text=f'''# 공개 부품 확장·작품 간 임계값 검증 v15

2026-11-28. **{outcome}** 기존 v8 연구 기준 모델을 자동 교체하지 않았으며 앱·서버의 승인 기능도 변경하지 않았습니다.

## 결과

같은 MAD-Real 누락124장·정상30장에 대한 원점수 비교입니다. 각 작품 정상은5장뿐입니다. 정렬 실패를 정상으로 처리해 수치를 높이지 않았습니다. 실제 사진 추론에서 정렬 실패는 판정null·재촬영입니다.

| 모델 | 누락 검출 | 정상 오경보 | Macro-F1 | 작품별 평균 AUC |
|---|---:|---:|---:|---:|
{tables}

각 셀은 `누락 검출 · 정상 오경보`입니다. 작품별로 가장 좋은 버전을 골라 합치지 않았습니다.

| 작품 | v8 | v13 | v14 | v15 판정만 변경 | v15 추가 이미지+판정 변경 |
|---|---:|---:|---:|---:|---:|
{per}

v15 최종 정렬 성공 부분에서는 {new['accepted_registration']['hits']}/{new['accepted_registration']['missing']}건 검출·정상 {new['accepted_registration']['false_alarms']}/{new['accepted_registration']['normal']}건 오경보입니다. 버전마다 정렬 성공 집합이 달라 이 부분 수치만으로 개선을 주장하지 않습니다.

Pig는 v14의6→13건, Elephant는3→11건으로 검출이 늘었지만 Pig 정상1장에 새 오경보가 생겼습니다. Bird는15→8건, Scorpion은13→9건, Unicorn은8→3건으로 검출이 줄었습니다. 전체 오경보는5→2건으로 줄었으나 전체 검출은59→58건입니다. 따라서 모든 작품의 성능을 함께 개선했다는 결론을 내리지 않았습니다.

최초 결과 뒤 누락을 더 중시하는 F2 기준도 탐색했습니다. 같은 내부 교차검증 점수와 동일한 오경보 제약을 사용하고, 선택된 규제로 판정층18개를 추가 GPU 학습했습니다. **선택된 모델과 경계가 같아 결과도 {follow['hits']}/124건·오경보{follow['false_alarms']}/30건으로 같았습니다.** 처음부터 계획한 주 실험인 것처럼 기록하지 않았으며 `recall-protocol.json`과 `results/recall`에 보존했습니다. 시험 정답으로 경계를 낮추거나 작품별 모델을 골라 합치지 않았습니다.

## v14가 놓친 원인

1. **다른 한 작품에서 고른 경계를 넘지 못했습니다.** Pig의 누락11장 미검출 중5장, Elephant의15장 미검출 중4장은 해당 시험 정상5장보다 점수가 높았습니다. 이는 사후 진단이며 시험 정상 최대점수를 학습·경계로 사용하지 않았습니다. `results/v14-diagnosis.json`에 사진별 점수와 임계값 차이가 있습니다.
2. **나머지는 정상과 누락 점수 자체가 겹쳤습니다.** Pig6장과 Elephant11장은 시험 정상 범위 안에 있었습니다. 임계값 조정만으로 모두 분리할 수 없습니다. Elephant 누락4장은 v14의 정렬도 실패했습니다. 가림·3D시점 차이·부품 영역 누락은 사진 전체 점수 조절로 해결되지 않습니다.
3. **합성 부품 분리 성능과 실제 누락 성능은 다릅니다.** v14의 분리 학습은 단일 부품 종류에 한정돼 있었습니다. 이번에는 형태를 늘렸지만 실제 오류 사진의 정답이 증가한 것은 아닙니다. 두 변경을 분리한 대조 실험도 위 표에 모두 남겼습니다.

실제 정상 사진의 전경 진단 그림에서도 Pig의 검은 윗부분을 놓치는 현상이 남았습니다. 합성 시험IoU 향상만으로 실사진의 어두운 부품까지 잘 분리한다고 볼 수 없습니다. Bird는 AUC0.9000→0.8818, Scorpion0.6957→0.6000으로 점수 순위도 나빠졌고, Unicorn은0.5143→0.5905로 순위는 개선됐는데 운영 경계를 넘는 누락이 줄었습니다. 영역·정렬·점수·경계를 함께 바꾼 결과이므로 각 감소를 단일 원인으로 확정하지 않았습니다.

## 새 공개 자료와 실제 학습

[Houdini Lego SDG](https://huggingface.co/datasets/nathankimnguyen412/houdini-lego-sdg)의 v3에서 **새 사진{acq['images']:,}장·인스턴스{acq['instances']:,}개·7종 부품**을 받았습니다. 총 이미지 {acq['bytes']:,}바이트, 공개 카드 CC BY4.0, 고정 revision `{acq['source_commit']}`입니다. 기존 v2의1,000장과 함께 사용했습니다. 이미지ID로 학습/개발/시험을 고정했고 SHA256 중복을 제거했습니다. 실제 경사 학습 **{seg['train']:,}장**, 개발{seg['val']}장, 시험{seg['test']}장입니다. 받은 사진을 모두 학습했다고 세지 않았습니다.

계정·이름·이메일·소속을 제출하지 않고 익명 다운로드했습니다. [MAD 공식 자료](https://github.com/EricLee0224/PAD)의 기존 실제 정상·누락 정답으로 별도 누락 판정층을 학습했습니다. 새 SDG 자료에는 조립 누락 정답이 없으므로 오류 자료로 부풀리지 않았습니다. 이 회차에서 종이접기 오접기 학습은 하지 않았습니다.

- **부품 영역 신경망:** v14 체크포인트에서 시작해 ResNet18 stem/layer1~3와 decoder {seg['parameters']:,}파라미터를 로컬 GPU 미세조정했습니다. 12epoch,256픽셀,batch16,AdamW,encoder1e-4/decoder1e-3,가중BCE+Dice,BN통계 고정입니다. 개발IoU로{seg['selected_epoch']}epoch를 선택했습니다. 인코더 최대 가중치 변화 {seg['max_encoder_delta']:.6f}를 확인했습니다. 단순히 기존 점수를 재계산한 것이 아닙니다.
- **분리 시험 IoU:** 기존 v2 {seg['before_test_iou']['v2']:.4f}→{seg['after_test_iou']['v2']:.4f}, 새 v3 {seg['before_test_iou']['v3']:.4f}→{seg['after_test_iou']['v3']:.4f}. 같은 합성 생성기 분포의 부품/배경 분리 수치이며 실조립 오류 정확도가 아닙니다. 시험 결과는 모델 선택에 사용하지 않았습니다.
- **정상 대응과 누락 보존:** 기존 후보 정상사진 안에서 전경 SIFT 정렬을 다시 계산했습니다. 검사 영역과 정상 예상 영역의 합집합을 사용해 사라진 부품 자리도 남겼습니다. 고잔차 위치를 이동시키지 않는 v12 규칙은 유지했습니다. 오류 마스크는 참조 선택·영역 생성에 쓰지 않았습니다.
- **누락 판정층:** 작품·정상/누락 균형 BCE와 작품 내 순위 손실, L2를 사용하는110파라미터 선형층을 GPU 학습했습니다. 평가 작품과 다음 예약 작품을 제외한4작품만 학습합니다. 그4작품 안에서 다시1작품씩 제외한 예측으로 규제와 임계값을 선택합니다. 단일 개발 작품에 경계를 맞추는 문제를 줄이려는 변경입니다.
- **정상 지원으로 점수 기준 보정:** 작품별 정상10장을 하나씩 제외해 계산한 정상 로짓의 중앙값/분산과 학습 작품 분산을 사용합니다. 정상 지원을 제공받는 조건이므로 정상 예시 없이 모든 작품을 알아서 검사하는 모델은 아닙니다. 시험 정상·누락 정답으로 경계를 고르지 않았습니다.

내부 검증의 전체 정상 FPR20%이하·작품별40%이하에서 평균 작품 F1을 최대화했습니다. 이 제약은 **내부 검증 조건**이며 새로운 작품에서 오경보율을 보장하지 않습니다. 모든 판정 선택을 저장한 뒤 해당 평가 작품을 계산했습니다. 초기값3개의 판정 불일치는{var['disagreement_images']}장, 점수 표준편차 평균은{var['mean_score_std']:.3g}입니다. 분리 신경망은 초기값1개만 학습했으므로 전체 신경망의3회 반복 안정성을 검증했다는 뜻은 아닙니다.

## 영역과 정렬 사후 진단

| 작품 | 실제 누락 마스크를 영역에 포함한 비율 | 정상 정렬 성공 | 누락 정렬 성공 |
|---|---:|---:|---:|
{covered}

위 비율은 주석 마스크를 이용한 **사후 포함 범위**입니다. 새 오류 위치 IoU가 아닙니다. CLI는 검증된 부품 위치나 수정 순서를 출력하지 않으며 `research_locations=[]`를 유지합니다.

## 실행 방법·검증·개인정보

프로젝트 루트의 기존 GPU 환경에서 실행합니다. 실제 사진과 동일한 작품·조립 상태의 정상 참조를 사용해야 합니다. 현재 지원 통계는 공개6작품용입니다. 새로운 작품은 정상 지원 통계와 검증 자료를 준비해야 합니다.

```powershell
.\\.venv-gpu\\Scripts\\python.exe research/calibration_v15/predict.py photo.jpg --reference normal.jpg --reference normal2.jpg --work Pig
.\\.venv-gpu\\Scripts\\python.exe research/calibration_v15/verify.py
```

첫 참조는 기존 전역 참조, 나머지는 동일한 후보 목록입니다. 재학습 순서는 `fetch_sdg.py`→`train_seg.py`→`prepare.py`→`prepare_aligned.py`→`train.py --arm control` 및 `train.py --arm expanded`→`region_audit.py`→`verify.py`입니다. 완료 학습 덮어쓰기는 거부하므로 새 실험 폴더를 사용해야 합니다. 원본 공개 자료와 이전v12특징 캐시가 필요합니다.

검증에서 모델{verify['models']}개 가중치 변경/학습 제외 작품, 평가 점수{verify['scores']}개, 내부 교차검증 점수{verify['oof_scores']}개, 실제 사진 추론{verify['photo_cli']}건, 분리 시험IoU를 재계산했습니다. v8·v13·v14 공유ZIP 해시는 그대로입니다. 출력은 항상 `status=uncertain`, `can_advance=false`입니다.

학습은 이PC GPU에서 실행했습니다. 개인 사진 학습·외부 추적·외부 학습 업로드·계정 정보 제출은 하지 않았습니다. 알려진 로컬 사용자명·프로필경로·컴퓨터명 검사 일치0건이며, 모든 개인정보 유형을 자동 검출한다는 보장은 아닙니다. 공개 원본·캐시·진단 이미지·로그·가상환경은 공유ZIP에 넣지 않고git기본추적에서도 제외했습니다. 공개 저작자 출처와 라이선스는 보존합니다. MAD의CC BY-NC-SA4.0와SDG의CC BY4.0를 구분했습니다.

## 남은 작업

같은154장 시험을 여러 버전에서 반복 확인한 연구 비교입니다. v8은 과거 제외 작품 정상 학습 조건도 달라 완전히 통제된 비교가 아닙니다. 이번 결과로 임의의 레고·종이접기에서 안정적인 오류 판정이 완성됐다고 할 수 없습니다.

추가로 필요한 것은 같은 시점의 정상→부품 제거→복구, 누락 없는 시점·조명·배경 변화, 가림으로 판단할 수 없는 사례입니다. 공개 합성 부품 수만 늘려도 해결되는 문제가 아닙니다. 독립 공개 실사진 평가와 실제 촬영 회차를 따로 확보해야 합니다. 익명 작품/회차ID, 단계, 제거 부품ID, 위치 마스크, 가시성, 정상 대응 사진을 기록하고 촬영 회차 단위로 학습/평가를 나눕니다. 구체적 촬영표는 `docs/target-error-capture.md`와 `docs/capture-plan.md`를 유지합니다. 시연 작품은 임의 확정하지 않았습니다.
'''
    (R.parent/'docs/calibration-v15.md').write_text(text,encoding='utf-8');p=R.parent/'README.md';s=p.read_text(encoding='utf-8');intro=f"**v15는 공개 합성 부품 사진3,000장을 추가 확보하고 기존1,000장과 나눠 GPU 미세조정했습니다.** 전체 누락{new['hits']}/124건·오경보{new['false_alarms']}/30건(v14:59건·5건)이며 Pig{new['by_category']['Pig']['hits']}/17건·오경보{new['by_category']['Pig']['false_alarms']}/5건, Elephant{new['by_category']['Elephant']['hits']}/18건·오경보{new['by_category']['Elephant']['false_alarms']}/5건입니다. v8은 유지합니다. [원인·대조 실험·실행·남은 작업·개인정보 검사](docs/calibration-v15.md)를 참고하세요.\n\n"
    if '**v15는 공개 합성' not in s:s=s.replace('**v14는 공개 합성',intro+'**v14는 공개 합성');p.write_text(s,encoding='utf-8')
    dump(out/'promotion-decision.json',{'promoted':False,'retained':'v8 research baseline','primary':'expanded/ensemble','v14_joint_target_met_on_reused_test':passes,'reason':'Historical reused small benchmark; no automatic production model replacement; all work groups reported.','can_advance':False});print('Report and README updated',flush=True)
if __name__=='__main__':main()
