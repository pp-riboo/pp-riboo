# LEGO V3 Phase 3: RGB-D pilot renderer

Requires installed Phase 1, Phase 2, geometry fix, and successful convert report. Does not overwrite V2 or geometry code. Run on the Mac in the project root, with the same working BlenderProc installation used for V2 (worker requires Blender 4.2.1). Host Python needs NumPy and Pillow.

```sh
python3 -m unittest discover -s tests -p 'test_v3_render.py' -v
python3 scripts/build_render_v3.py --dry-run
python3 scripts/build_render_v3.py --assembly 31066/rover --step 5 --views 1 --run-id smoke_v3
python3 scripts/build_render_v3.py --run-id pilot_v3
```

The dry run verifies the geometry plan, selected source/parts/error/BLEND task fingerprints and counts actual eligible and review-only candidates. A PASS is not a physical guarantee. If the chosen smoke stage has no eligible errors, select a stage with an eligible candidate according to the dry run. The run ID separates smoke and full output. Identical commands resume verified batches. If rendering fails, recovery retains the job and partial output. Do not install changes while a run is active. The first real run is a compatibility test: Blender and BlenderProc were unavailable in the authoring environment.

Each normal worker renders the reference and normal query for all views. Each eligible error worker renders all its planned views, using the normal worker's frames.json. Stage camera is anchored to normal geometry, same K for pilot, planned roll/elevation/azimuth, projected bounding-box framing. Reference and query have the same pose but independent environment seeds; normal/error share query environment. Floor color and light position, rotation, energy and color are animated at frame boundaries. No new textures, clutter, hands or off-angle pairs in this phase. RGB uses original materials; logical instance IDs group compound parts, preserving component matrices in annotation. Depth uses BlenderProc's non-antialiased depth output, validated against sampled geometric raycasts. Background depth is NaN. A depth/segmentation mismatch is an explicit failure, not silently ignored. Transparent components may need a separate validity treatment after actual validation.

Outputs under `dataset/v3_render/<run-id>/`:
- `products/<product>/<assembly>/<step>/normal/{reference,normal_query}/view_NNNN/`
- `products/<product>/<assembly>/<step>/errors/<case>/error_query/view_NNNN/`
- RGB, uint16 instance mask, object mask, float32 depth.npy, annotation.json. Error views additionally contain target_mask.png. Normal samples have no target-specific mask; the pair-specific expected mask is derived from the normal instance map.
- `pairs/<product>/<assembly>/<step>/<case>/view_NNNN/`: expected, actual and correction masks in the shared query camera frame.
- `manifests/pairs_<selection>.csv`: paired references and queries; repeated normal queries point to the same image. Preliminary visibility quality flag is a heuristic (100 visible pixels and local RGB MAE >=2), not a validated observability label. Do not train on this alone or use target metadata as inference input.
- `reports/render_<selection>.json`, logs, recovery, batch complete.json hashes.

Tests cover camera framing, coordinate round-trip, deterministic independent environment, ID and depth validation, logical transforms, output layout and expected/actual masks. No actual Blender rendering was executed here. Different-view matching, product split, stage recognition, and real photo evaluation are subsequent phases.
