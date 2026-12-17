# V3.2 Mac 기존 Geometry 렌더링 재개

기존 `lego_v32_full_generation.zip` + `lego_v32_full_mac_patch.zip` + `lego_v32_full_mac_launch_fix.zip` 적용 상태가 필요합니다. 이번 패치는 `scripts/render_v32_full_mac_existing.py`와 테스트 파일만 추가합니다. 기존 geometry/renderer 코드를 덮어쓰지 않습니다.

실행 중인 기존 pack.py 또는 generate.py는 각 터미널에서 Ctrl+C로 종료하십시오. 이미 종료했다면 아무것도 더 종료하지 마십시오. 기존 `runs/v3_geometry/full_v32_312` 및 `results/v32_full/canonical`과 `dataset`을 삭제하지 마십시오.

```bash
cd ~/Desktop/P_project/lego-ai
unzip -n ~/Downloads/lego_v32_mac_existing_geometry.zip
python3 -u scripts/render_v32_full_mac_existing.py --preflight-only
```

`[EXISTING GEOMETRY REPORT PASS]`, `[BLENDERPROC CLI PASS]`, `[MAC PREFLIGHT PASS]`, `[RENDER ONLY PREFLIGHT PASS]` 확인 후:

```bash
python3 -u scripts/render_v32_full_mac_existing.py \
    --run-id full_v32_312_mac_fix \
    2>&1 | tee -a full_render_mac_existing.log
```

기존 보고서, 저장된 plan SHA-256 및 312단계 범위를 확인한 후 기존 renderer로 직접 들어갑니다. `build_geometry_v3.py`는 실행하지 않습니다. 따라서 전체 Shadow/LDraw fingerprinting 및 geometry 재생성은 생략합니다. 실제로 읽는 단계별 input.mpd, parsed parts, error files, BLEND, canonical cache 등의 기존 hash 검사는 그대로 합니다. 유효한 cache가 없을 때에만 새 canonical을 계산합니다. 원본 라이브러리 자체를 재검사하지 않는 것은 이미 성공한 변환 결과를 현재 렌더링의 입력으로 사용하는 의도적 결정이며, 라이브러리를 갱신해 geometry를 새로 만들려면 정식 generate.py 사용이 필요합니다.

```bash
# 별도 터미널
cd ~/Desktop/P_project/lego-ai
tail -n 40 full_render_mac_existing.log
find dataset/v3_render/full_v32_312_mac_fix/products -name rgb.png | wc -l
```

첫 stage에서 실제 RGB 파일이 만들어지는지 확인합니다. 첫 단계는 부품 하나만 있어서 오류 상태가 0개일 수 있으며, 그 경우 기준/정상 이미지 8장입니다. `reports/progress.json`은 stage 완료 또는 실패 이후 업데이트됩니다. 기존 run contract가 현재 코드와 다르면 중단됩니다. 원인을 확인하고 기존 이미지를 보존한 상태에서 별도의 `--run-id full_v32_312_mac_renderonly`를 사용할 수 있습니다. 중단된 렌더링은 같은 코드와 동일 run-id로 재개합니다. 기존 runner의 첫 stage 또는 worker 실패 즉시 중단 동작을 유지합니다. 다른 stage 단위 검증 실패는 기존 runner가 별도로 기록할 수 있습니다.

검증 범위: 기존 12개 테스트 및 신규 7개 모의 테스트 PASS. 실제 Mac Metal 렌더링 실행은 미검증입니다. Mac의 파일 I/O 문제는 이 패치가 해결하는 대상이 아니며, 기존 `.blend` 파일 읽기에서도 지연될 수 있습니다. 보고서가 없거나 FAIL이면 검증을 건너뛰지 말고 실패 원인을 확인하십시오.
