# V3.1 scale-up profile

Adds only configs/scaleup_v31.json. Requires the existing V3 geometry fixes and V3.1 renderer. Does not overwrite the pilot.

The existing planner selects early/middle/late for 9 enabled assemblies (27 stages, 5 product groups), up to 2 errors per type and 8 views. Maximum 162 error states and 1728 unique RGB-D samples; actual counts depend on geometry and visibility checks. Use 31048, 31066, 31157, 31161 for development/training and reserve 31153 for validation. 21005 and 31039 are not included, preserving the proposed final test groups. 31146 is not registered in the existing catalog and is not included. No training code is included; the old pilot trainer requires exactly 9 stages and 3 products and cannot directly consume this manifest.

```bash
python3 scripts/build_dataset_v3.py --input-dir assets/omr --config configs/scaleup_v31.json --dry-run
python3 scripts/build_geometry_v3.py --plan results/v3_planning/scaleup_v31_plan.json --assembly 31153/modern_house --stop-after convert
python3 scripts/build_render_v31.py --plan results/v3_planning/scaleup_v31_plan.json --assembly 31153/modern_house --step 75 --run-id scaleup_v31
```
Check PASS and images before continuing. New geometry workspace is runs/v3_geometry/scaleup_v31. New dataset is dataset/v3_render/scaleup_v31. Same run ID and options permit SHA-verified reuse of complete stages.

```bash
python3 scripts/build_geometry_v3.py --plan results/v3_planning/scaleup_v31_plan.json --stop-after convert
python3 scripts/build_render_v31.py --plan results/v3_planning/scaleup_v31_plan.json --run-id scaleup_v31
```

Verified planning with original Phase 1 planner and all 14 supplied MPDs: 27 stages, 162 maximum error states, 1728 maximum RGB-D images. Geometry/render execution not tested here. This intermediate dataset does not prove the final model will improve; avoid training on the held-out validation product or final test products. 
