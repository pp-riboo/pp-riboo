from utils24 import *
import ast

def literal_assignment(path,name):
 tree=ast.parse(path.read_text(encoding='utf-8-sig'))
 for node in tree.body:
  if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets):return ast.literal_eval(node.value)
 raise AssertionError('Expected registry missing')

def main():
 a=read(ROOT/'results/lineage-audit.json');s=read(ROOT/'results/lineage-supplement.json');adapters=literal_assignment(R.parent/'server/app/research_inference.py','ADAPTERS');aux=literal_assignment(R.parent/'server/app/auxiliary_research.py','AUXILIARY_ADAPTERS');registered=[]
 for name,(area,folder) in {**adapters,**aux}.items():
  base=R/area/folder;manifest=read(base/'manifest.json');assert sha(base/manifest['checkpoint'])==manifest['checkpoint_sha256'];registered.append({'id':name,'family':area,'source_registered':True,'checkpoint_verified':True,'unity_photo_list':name in adapters,'guide_approval':False})
 registry={'v23_direct_weights':a['v23_direct_trained_checkpoints'],'warm_start_edges':a['warm_start_edges'],'families':s['families'],'registered_api_models':registered,'research_enabled_by_default':False,'runtime_environment_toggle_inspected':False,'v24_training_complete':(ROOT/'results/detector-training.json').exists() and (ROOT/'results/region-training.json').exists(),'v24_api_registered':False,'v24_unity_applied':False,'automatic_approval':False,'no_training_knowledge_percentage_claimed':True};dump(ROOT/'results/model-status.json',registry)
 rows=[]
 for r in s['families']:
  status='학습 산출물·결과 기록 있음' if r['training_status'].startswith('artifact') else '자료/조사; 이 폴더 학습 완료 근거 없음'
  relation={'direct components':'직접 로드 부품 있음','partial warm-start ancestry':'일부 가중치의 초기값 조상','separate retained task/model':'별도 보존; v23 미로드'}[r['v23_relationship']]
  app='사진 연구 API 등록' if any(x['family']==r['family'] and x['unity_photo_list'] for x in registered) else '보조 연구 API 등록' if any(x['family']==r['family'] for x in registered) else '현재 앱/API 미등록'
  rows.append(f"| `{r['family']}` | {r['task']} | {status} ({r['model_or_memory_artifacts']}개) | {relation} | {app} |")
 report='''# 이전 학습 자료·모델 계승 전체 감사

감사 대상은 이 프로젝트의 `research` 38개 기존 연구 폴더입니다. 다른 PC 파일은 수정하지 않았습니다. 산출물·학습 기록·실제 로드 코드·다운로드 해시를 대조했습니다. “학습 완료”, “후속 모델에 계승”, “연구 API 등록”, “Unity 가이드 승인 적용”을 서로 구분합니다.

## 사진을 버렸는가?

**확인 가능한 다운로드/학습 목록 38,870개 파일 경로가 모두 존재하고 저장된 SHA256과 일치했습니다. 불일치·누락은 0개입니다.** 이미지뿐 아니라 마스크·카메라 정답·CAD·영상·압축 파일·메타데이터를 포함합니다. 사진 38,870장을 모두 학습했다는 뜻이 아닙니다. 감사 중 삭제한 파일은 없습니다. 기록이 없는 과거의 모든 삭제 여부까지 증명할 수는 없습니다.

기존 `.pt` 산출물 1,399개(서로 다른 파일 내용 1,356개)가 남아 있습니다. 교차검증별 판정층, 초기값별 모델, 특징 메모리, 중간 후보와 복사본이 포함되므로 서로 다른 대형 비전 모델 1,399개로 세면 안 됩니다.

- **보관만 됨**: 다운로드했지만 해당 실험에서 선택하지 않은 사진·원본 영상·원본 압축 파일.
- **학습에 사용됨**: 해당 버전 학습 분할에서 경사 업데이트 또는 정상 특징 메모리 구축에 사용.
- **개발/평가 전용**: 정해진 역할을 지키기 위해 학습에 넣지 않은 자료. 버린 자료가 아님.
- **가중치만 계승됨**: 새 모델을 이전 체크포인트에서 시작. 모든 과거 사진의 지식이 완벽하게 보존된다는 보장은 없음.
- **별도 모델로 남음**: 다른 문제를 풀거나 성능이 부족해 현재 경로에서 로드하지 않음. 학습 자체가 취소된 것이 아님.

## v23에 실제로 연결된 것

v23은 학습 체크포인트 **7개**와 고정 SAM을 조합합니다. 하나의 모델이 v1→v23의 모든 지식을 순서대로 누적한 구조가 아닙니다.

| v23 구성 | 초기값/계승 | 학습 자료와 역할 |
|---|---|---|
| v20 영역 검출 CNN | ImageNet → v14 분할 → v15 분할 → v19 검출 → v20 검출 | 마지막 v20 단계 실사진 학습 2,640·개발 400; 이전 합성 분할 학습은 가중치 경유 |
| v20 시점 CNN | ImageNet에서 별도로 시작 | 실사진 학습 2,640·개발 400과 정상 렌더; v19 시점 모델을 이어 학습한 것이 아님 |
| v21 국소 대응 CNN | ImageNet에서 별도로 시작 | 실사진 학습 2,640장에서 학습 대응쌍 5,280개, 개발 800쌍; 깊이·CAD 대응 |
| v22 목표 영역 비교 CNN | v20 시점 CNN을 미세조정 | 실사진 학습 3,429·개발 480, 정상 렌더 대응 |
| v22 전체 형상 검증 CNN | v21 국소 대응 CNN에서 초기화 | 학습 7,199쌍·개발 960쌍; 사진 수와 대응쌍 수는 다름 |
| v23 영역 판단층 | 새 작은 신경망 | 학습 사진 200·개발 80에서 실제 검출 후보 학습; 위 특징 모델은 고정 |
| v23 정렬 판단층 | 새 작은 신경망 | 학습 사진 100의 정렬 후보 1,886개·개발 사진 80; 위 특징 모델은 고정 |

`lego_mad_v2/weights/resnet18-f37072fd.pth`는 폴더 이름과 달리 **공식 ImageNet 사전학습 가중치**입니다. 이것을 불러왔다고 MAD 오류 학습을 계승한 것은 아닙니다. 같은 버전 폴더의 모델이라도 어느 체크포인트를 로드했는지 확인해야 합니다.

v22에서 추가 확보한 실사진 869장은 **학습 789 + 개발 80**입니다. v22 목표 비교 모델은 789장을 학습했지만 v20 검출기는 고정돼 그 사진으로 업데이트되지 않았습니다. v23 판단층도 일부 사진만 골랐습니다. 이것이 “일부 반영”의 구체적인 예입니다.

데이터 개수로 “과거 지식의 몇 %가 남았다”고 계산할 수는 없습니다. 정확히 확인할 수 있는 것은 초기 체크포인트, 바뀐 가중치, 학습 분할, 실제 추론 로드 경로입니다.

## 전체 연구 폴더별 상태

아래 개수는 학습/메모리 `.pt` 산출물 개수이며 고유 모델 수나 학습 사진 수가 아닙니다. 완료 근거는 보관된 체크포인트와 학습·평가 기록이며 이번에 모든 과거 실험을 다시 학습했다는 뜻은 아닙니다.

| 폴더 | 학습/자료 목적 | 완료 근거 | v23 연결 | 앱 연결 |
|---|---|---|---|---|
'''+'\n'.join(rows)+'''

## 앱에 적용된 범위

사진 연구 API에 IndustReal v1/v2/v3와 MAD v1/v2/v3, 보조 API에 OrigamiTrace 진행도와 EgoOops 영상 v1/v2가 소스에 등록돼 있습니다. 등록된 9개 체크포인트의 해시를 확인했습니다. Unity 사진 연구 화면은 사진 API 목록을 사용합니다. 연구 기능은 설정 기본값이 꺼져 있으며, 현재 실행 중인 서버의 환경변수 값은 이번 감사에서 확인하지 않았습니다.

**v4 이후 연구 번호와 v19~v24 정렬 실험은 현재 서버 어댑터/Unity에 자동 연결돼 있지 않습니다.** 예전 문서의 “v8 유지” 등은 비교 기준 연구 모델을 유지한다는 뜻이지, 앱의 기본 모델이 v8이라는 뜻은 아닙니다. 가이드 승인 분석기는 여전히 unavailable이며 연구 추론은 모두 `can_advance=false`입니다.

## 재활용한 자료와 제외 이유

v24는 미반영됐던 **789장**까지 포함한 실사진 학습 **3,429장**과, 보관 중인 SDG 학습 **3,200장**을 함께 반복 학습합니다. 실사진 개발 480·SDG 개발 400·SDG 시험 400은 학습에 넣지 않습니다. v23 영역 판단 학습은 200→400장으로 늘리고 기존 200장을 모두 포함합니다.

종이접기 완성 형태 21종 사진, 정상 접기 진행도 사진/도면, EgoOops 시간적 오류 영상, MAD 누락 사진, LAD 오류 박스는 계속 보관합니다. 이 자료들은 정상 CAD의 카메라·영역 정답과 동등하지 않아 v24 정렬 학습에 임의로 섞지 않았습니다. 특히 오류 박스를 전체 레고 영역 마스크로, 정상 접기 단계를 오접기 라벨로 바꾸면 잘못된 학습이 됩니다. 이미 사용한 시험 자료를 추가 학습에 넣고 같은 시험으로 개선을 주장하지도 않습니다.

이전에 확보한 DINOv2 기반 모델과 공식 기초 가중치도 보존돼 있지만 이번 v24 경로에는 연결하지 않았습니다. 크기와 입력 계약이 다른 체크포인트를 단순 합산해 지식을 합칠 수 없습니다. 별도의 개발 분할에서 특징 비교/증류 실험을 해야 합니다.

## 점검 결과와 남은 오류

- 파일 삭제/체크포인트 소실: 확인한 목록에서 없음. 원본 자료와 모든 이전 모델을 보존.
- 새 사진의 검출기 미학습: v24에서 789장을 검출기 학습에 추가.
- 이전 합성 영역 검출 성능 저하: 학습 자료 재사용으로 개선을 시험. 실사진 성능과 별도로 비교.
- 영역 후보가 실제 목표가 아닌 주변 물건인 문제: 기존 후보를 유지하고 새 후보를 추가한 후 실제 후보의 전체 포함률·순도·IoU로 판단층 재학습.
- 일부 대응점만 맞거나 반대 방향을 선택하는 문제: 기존 전체 형상 검증을 유지하고 서로 다른 방향의 경쟁 후보 보류 조건을 개발 자료에서 검사. 대칭 CAD의 색·부품 식별점이 없는 문제 자체는 학습 횟수만으로 해결되지 않음.
- 정상/가림/대상 없음의 구분: 별도 자체 CAD 렌더 시험. 가림을 실제 부품 누락 정답으로 취급하지 않음.
- 실제 오접기/부품 누락/수정 방법: 이번 정렬 학습의 정답에 없음. 현재 정렬 인식률을 실제 오류 판정률로 부를 수 없음.
- 서버: 기존 API·보조 모델·업로드·테스트/실제 승인 분리 37개 시험 통과. 테스트 의존성의 사용 중단 예정 경고 1개는 기능 실패가 아님.
- 실기기: Android 기기가 없어 3D·AR 실기기 검증은 여전히 미완료.

정상 CAD의 대칭을 구별하려면 색 포함 메시/부품 ID, 앞뒤를 지정할 기준 부품, 또는 정상 참조 사진이 필요합니다. 실제 오류 모델에는 같은 작품·단계의 정상→오류→수정 후 사진과 오류 마스크, 부품 ID/접기선·방향 라벨, 촬영 회차가 다른 평가 자료가 필요합니다. 기존 `docs/target-error-capture.md`와 `docs/capture-plan.md`의 형식을 유지합니다.

## 근거와 개인정보

`research/alignment_v24/results/lineage-audit.json`에 체크포인트 SHA256, 코드의 로드 근거, 파일별 보존 검사가 있고 `lineage-supplement.json`에 종이접기/영상 추가 검사가 있습니다. `model-status.json`은 앱 상태와 학습 상태를 분리한 요약입니다. 상세 성능·실행·패키지 검증은 `docs/consolidation-v24.md`를 참조하십시오.

기존 공개 자료만 사용했으며 새 다운로드·외부 학습·실험 추적·업로드·이름/이메일/소속 제출은 하지 않았습니다. 공개용 묶음에는 원본 미디어, 사용자 경로, 계정 정보, 환경, 로그, 캐시를 넣지 않습니다. 사용자 개인정보가 없는 자체 렌더만 별도 시험에 사용합니다.
'''
 (R.parent/'docs/training-lineage-v24.md').write_text(report,encoding='utf-8');print('Lineage report and model status saved',flush=True)
if __name__=='__main__':main()
