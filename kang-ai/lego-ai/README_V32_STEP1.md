# V3.2 — 1단계: 기준 촬영 각도 선정 대상 추출

기존 V3/V3.1 작업물을 읽기만 하는 추가 스크립트. Blender 변환, 오류 생성, 렌더링, 학습을 하지 않는다. 기존 스크립트나 geometry_state.json을 수정하지 않는다.

## 설치/실행 (Mac)

```bash
cd ~/Desktop/P_project/lego-ai
unzip -n ~/Downloads/lego_v32_step1_targets.zip
python3 -m unittest discover -s tests -p 'test_v32_targets.py' -v
python3 scripts/build_v32_targets.py --plan results/v3_planning/pilot_v3_plan.json
```

기존 pilot_v3 geometry workspace가 필요하다. plan SHA256, input.mpd SHA256, 바로 이전 단계 및 현재 단계의 parsed_parts JSON SHA256을 검증한다. 변환 완료 기록이 있으면 정상 BLEND의 SHA256도 검증한다. 실행 중인 geometry 작업은 공유 잠금 때문에 접근이 거부될 수 있다. 기존 작업을 삭제하지 말고 종료 후 재실행한다.

결과: `results/v32_canonical/pilot_v3_targets.json`. 터미널 전체 요약을 공유하면 된다. `ready_for_view_selection`이 9이면 다음 단계로 넘어갈 준비가 된 것이다(파일 무결성 기준이며 실제 가시성 검증은 아직 하지 않음). 9보다 작으면 정상 BLEND 준비 여부를 확인한다. 같은 내용은 재실행 가능하며 기존 출력과 달라졌을 때는 `--output`으로 별도 이름을 지정한다. 기존 manifest와 다른 결과를 자동 덮어쓰지 않는다.

## 추출 정책

- step n과 n-1 비교(선정된 직전 Pilot 단계가 아님).
- step 1은 전체 신규. 동일 부품 번호라도 instance_id가 다르면 별도 부품.
- 누적 MPD 단계에서 기존 인스턴스가 사라지거나 변경되면 명시적 실패. 임의 재매칭 금지.
- 정상 모델 및 신규 부품 정보만 사용. 오류 모델, 오류 정답, 테스트 라벨로 각도 선정하지 않음.
- 신규 부품의 LDraw 위치/행렬, ID, 색상, 소스 정보를 저장한다. 삽입 원점 범위/평균은 기하학적 메시 경계나 가시 면적이 아님.
- MPD 최상위 비어 있지 않은 STEP 번호는 공식 LEGO 설명서 단계와 일치한다고 보장하지 않음. 앱 단계와 매핑 필요.

## 검증 결과 (격리된 Linux 환경)

- 기존 Phase 1의 실제 14 MPD로 Pilot 계획 생성. SHA256 `688a9670a0a864d683a38ffd5dfc148e86fcc1061d2a5ca88f1365a05103c54b`.
- 기존 Phase 2 부품 파이프라인 `--stop-after parts` 실행 성공, 실제 신규 부품 49개 / 9단계.
- 신규 단위 테스트 10개 통과.
- 실제 Mac의 BLEND 파일 및 작업 기록은 여기서 접근할 수 없으므로 BLEND 검증 및 후보 각도 선정은 미실행.
- 2단계는 정상 BLEND에서 대상 인스턴스 가시성을 평가하고 기준 각도를 선택하는 작업. 이 패키지에는 포함하지 않는다.
