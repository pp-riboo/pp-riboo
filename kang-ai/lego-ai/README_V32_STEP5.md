# V3.2 Step 5: matched restricted-angle pilot

Additive files only. Requires the existing V3.1 renderer helpers (`scripts/v3/render_common.py`, `scripts/v3/render_v31_common.py`), the original pilot geometry, and the approved `results/v32_canonical/pilot_v32_canonical.json`. Same Python NumPy/Pillow and BlenderProc / Blender 4.2.1 environment as V3.1. Do not replace existing files or regenerate geometry.

## Run on Mac

```sh
python3 -m unittest discover -s tests -p 'test_v32_render.py' -v
python3 scripts/build_render_v32.py --dry-run
python3 scripts/build_render_v32.py --assembly 31066/rover --step 5 --views 1 --run-id pilot_v32_smoke
python3 scripts/build_render_v32.py --run-id pilot_v32
```

`--views` is matched quartets per stage, not total angles. Smoke tests exactly 0,5,10,30 degrees. Full uses four matched quartets: angles at 100%,25%,50%,75% of each condition's cap. The 0 condition uses exactly equal reference/query pose, independent environments. Each quartet shares its reference orientation, camera intrinsics, target, distance, and reference/query environment seeds across all four conditions. Distance may be increased from the approved guide to fit the same normal geometry across the entire quartet, with small shared jitter. Orbital direction is chosen deterministically with physical elevation bounds; no error labels or erroneous geometry determine the camera. Normal and error queries share the same pose and environmental parameters. No GT query depth/masks/pose are intended as inference inputs. 30-degree control uses the same canonical anchor, not V3.1's different absolute views.

All eight approved stages; Peacock 42 deferred. Maximum 24 existing eligible errors, 128 references + 128 normal queries + 384 errors = 640 RGB-D outputs (upper bound before checking eligibility). 128 references include repeated reference poses/environments across matched conditions, not independent samples. Old V3.1 runs remain intact. Existing errors on older parts are preserved and marked `target_is_new` in pair records and error samples; camera targets concern newly added parts, so some errors may be unobservable. Never call such errors normal.

Output: `dataset/v3_render/pilot_v32/` with `products/`, `reports/render_*.json`, and `manifests/`. `pairs_*.json` contains all eligible candidate state/view pairs including review/partial. `judgement_samples_*.json` has individual quality-passed samples. `matched_samples_*.json` uses the same normal/error matched IDs across all four conditions (errors must pass the observability heuristic in all four); report matched class counts and coverage independently to avoid overstating performance by excluding hard cases. Use both matched and all-pair evaluation; train/evaluate splits must keep the same state/view quartet together and separate held-out products or states. Matched IDs are not independent observations across conditions. Old V3.1 trainer is not compatible; training is a separate next step.

Re-run same command after interruption. New run IDs required if code or run contract changes. Smoke and full use separate run IDs. No actual Blender run performed in package authoring environment; actual Mac geometry verification, quality gates and depth validation are pending. Tests use synthetic boxes and input metadata; uploaded canonical digest and original MPD-derived plan matched; 128 camera pairs on proxy bounds passed.
