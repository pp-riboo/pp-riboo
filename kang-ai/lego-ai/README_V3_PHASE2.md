# V3 Phase 2: geometry generation

Install alongside Phase 1 in the project root. This archive does not replace V2 files or the Phase 1 planner. Python 3.9+ with NumPy required. Actual error generation/conversion requires Blender 4.2.1, ImportLDraw, LDraw and Shadow libraries. Rendering is not included.

## Commands (project root)

```bash
python3 scripts/build_geometry_v3.py --stop-after parts
python3 scripts/build_geometry_v3.py --stop-after preflight
python3 scripts/build_geometry_v3.py --stop-after connectivity
python3 scripts/build_geometry_v3.py --assembly 31066/rover --stop-after errors
python3 scripts/build_geometry_v3.py --assembly 31066/rover --stop-after convert
```

Default plan: results/v3_planning/pilot_v3_plan.json. Default MPD directory: assets/omr. Optional flags: --plan, --input-dir, --runs-dir, --ldraw, --shadow, --blender, --assembly (repeatable), --max-move.

Outputs: runs/v3_geometry/pilot_v3/{product_id}/{assembly_id}/. Run again with same plan and configuration to resume. Task outputs are hashed. If source, code, or configuration changes, use a new --runs-dir (do not overwrite completed workspace). A failed error stage is quarantined before retry. Do not modify generated files or geometry_config.json by hand.

All normal stage parts are required by the original error generator's normal-state duplicate check and previous-stage comparison. Only planned stages get snap/connectivity/error/BLEND work. The final-stage relative-pose optimization requires validated cumulative part IDs/transforms; it is not a guarantee of speed or physical correctness. Error candidate order is seeded; the original candidate checks remain. Candidate labels retain verified=false. Zero error candidates are allowed.

Preflight recursively checks referenced geometry and fingerprints reachable geometry and all Shadow DATs. Direct Shadow hit count is not full snap parsing coverage. Real library and ImportLDraw compatibility require local execution. All tasks through parts and the identical-command resume were verified with the uploaded 3 pilot MPDs. The included unit tests use small synthetic libraries; no Blender available in the verification environment. Geometry worker conversion, snap parsing and error candidate generation have not been run against the user's installed libraries. Depth/rendering and multi-view matching come later.

Unit tests: `python3 -m unittest discover -s tests -p 'test_v3_geometry.py' -v`.
