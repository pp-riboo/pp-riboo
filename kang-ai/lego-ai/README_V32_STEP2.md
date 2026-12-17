# V3.2 step 2: normal-only canonical view candidates

Requires existing step 1 `scripts/build_v32_targets.py`, target manifest and verified V3 geometry, and Blender 4.2.1. Adds files only. No existing blend, dataset, geometry-state, or training files are modified. No BlenderProc render is performed. Blender's bundled NumPy is used for ray casting and ranking. Tests use host NumPy (already used in V3 rendering).

```sh
python3 -m unittest discover -s tests -p 'test_v32_views.py' -v
python3 scripts/build_v32_views.py --assembly 31066/rover --step 5
python3 scripts/build_v32_views.py
```

Defaults use `results/v32_canonical/pilot_v3_targets.json`, `runs/v3_geometry`, and the previous Mac Blender 4.2.1 location. Override with `--targets`, `--runs-dir`, `--blender`, `--output-dir` as needed. Run from project root. The one-stage smoke test is reused when running all stages. Output is in `results/v32_canonical/view_selection/pilot_v3_<contract hash>/`; each stage has view_result.json, geometric silhouette previews, complete.json, and log. Report path is printed at completion. Filtered and full reports are separate.

96 coarse candidates (15 degree azimuth intervals, elevation 15/35/55/75 degrees), 96x96 first-hit ray sampling; refine the top six plus best coarse view for each new instance at 256x256. Use normal model bbox, perspective intrinsics at 512x512, zero roll, positive Z-up elevation. Rank by target coverage (65%), capped target projected area (25%), whole object foreground occupancy (10%). Visible area threshold estimated 100 px at 512; threshold and weights are exploratory defaults. Greedy select up to three views for combined coverage, preferring a single view covering all targets. A REVIEW_VISIBILITY stage means at least one target remains below the threshold. It is not an execution failure. A stage with no visible targets is still reported for review. Transparent materials are treated as opaque in geometric raycasts. Thin parts and small projected areas may be undercounted. Not an exact isolated surface visibility ratio, attachment-contact score, real RGB render, or proof of error detectability. Coarse sampling may miss a better angle. No error model is read. Final guide angles need human review, RGB validation and tolerance tests in subsequent steps.

Normal geometry and input hashes are rechecked under a shared geometry lock. Stage outputs are written in temporary directories and hash-verified on reuse; changing code/config creates a different output run. Logs preserve worker failures. No geometry signature migration required. Unit tests verify pure math/selection; actual Blender ray casting requires the user's Mac. Official manual numbering remains unverified.
