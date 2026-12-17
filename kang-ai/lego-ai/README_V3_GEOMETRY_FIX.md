# V3 geometry patch (Phase 2.2)

Apply only after stopping any running V3 geometry jobs. This patch targets the shipped Phase 2 and Phase 2.1 preflight runner, not locally edited versions. Back up the existing scripts first, then unzip -o in lego-ai. No V2 code is replaced.

- Logical instance IDs support multiple Blender meshes. Direct matches are reserved first. Only unmatched assembly-only DAT files are recursively expanded from the actual local library or embedded MPD definitions; component ID, color, position and rotation must uniquely match. No extra mesh is silently deleted. Existing 1:1 BLENDs are still compatible (implicit component index 0 and count 1). Future V3 renderer MUST group meshes by instance_id and use logical part transforms, not component matrix_world as logical pose.
- Missing candidates: known articulation is rejected; unknown support is review-only, with training_eligible=false. Earlier stages can supply targets (up to 32 earlier candidates per step). Matching another normal stage is allowed for missing only, with stage_condition_required=true; target stage must be known. Position/rotation retain existing strict checks. Rotation additionally tries original mated snap pivots, at most 16 distinct positions per angle and within max_move. Eligibility means existing algorithmic screening, not verified physical validity.
- Existing exact-signature workspaces are migrated after checking all recorded hashes; original state is backed up. Error tasks and error BLEND tasks are invalidated; normal conversion, parts, snaps, connectivity remain. Incomplete/error folders are recovered, not deleted. Old error BLENDs not present in new conversion plan are moved to recovery at successful conversion completion. Use only the current conversion report as the source of truth. Failed raw BLENDs are retained under recovery.

Run:
```
python3 -m unittest discover -s tests -p test_v3_geometry_fix.py -v
python3 scripts/build_geometry_v3.py --stop-after errors
python3 scripts/build_geometry_v3.py --stop-after convert
```
Inspect errors_report.json counts, eligible_counts, review_only_counts, steps. Review-only labels must NOT enter default training manifests. A PASS is execution success, not a guarantee of full class coverage.

Validation performed here: Python compile, 7 unit tests (synthetic compound transform/color, extra mesh, ambiguity, direct geometry, cycle, workspace migration, missing eligibility). Blender 4.2.1, actual local LDraw definition of 60593c01.dat, importer output matrices and generated error geometry not available in this environment; real Mac execution required. The 322/325 log comparison was checked from uploaded MPD and raw conversion log: 3 60593c01.dat replaced by 3 60593.dat and 3 60602.dat.
