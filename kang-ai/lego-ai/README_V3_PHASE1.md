# LEGO AI V3 — Phase 1 (planning only)

Python 3.9+ standard library. No Blender, NumPy or GPU needed.

Install the archive contents at the existing lego-ai project root (use `unzip -n` to avoid overwriting files). Put the 14 uploaded MPDs, with their original filenames, in `assets/omr/`, or use `--input-dir` to point at their current folder. The original V2 scripts and output directories are untouched.

```sh
python3 scripts/build_dataset_v3.py --input-dir assets/omr --inspect-only
python3 scripts/build_dataset_v3.py --input-dir assets/omr --config configs/pilot_v3.json --dry-run
python3 scripts/build_dataset_v3.py --input-dir assets/omr --config configs/train_v3.json --dry-run
python3 -m unittest discover -s tests -p 'test_v3_planning.py' -v
```

Reports default to `results/v3_planning/`. A single file can also be inspected using `python3 scripts/v3/inspect_mpd.py 'path/to/model.mpd'`.

`products_v3.json` is an explicit, editable source/target catalog for the 14 uploaded files. Wrapper suggestions are advisory, not automatically selected. `enabled` means eligible for stage plans; `deferred` means optional side assembly; `final_only` means no useful multistage data. Unregistered files are reported, not scheduled. A missing registered file fails inspection. To add the old Truck, add its real filename and target to this catalog after inspecting it. The old Truck was not uploaded with this batch.

The pilot selects roughly 25%, 50% and 100% of nonempty Type 1 stages for Rover, Lakeside Lodge and Peacock; four views per stage and up to one error per type. The train profile selects all enabled stages, eight views and up to two errors per type. Normal reference and normal query are planned once per stage/view and shared with errors. Reference uses a separate environment seed; the query pair uses the same planned camera and environment. Camera contracts are planning requirements, not realized camera matrices. Actual projection, depth generation and validation, angle-offset pair creation, stage number compatibility with legacy splitter, physical errors, library coverage, render workers and split assignment are later steps. Upper-bound image counts assume every error budget is filled; no RGB was generated.

Actual verification with the 14 provided files: 14/14 parsed, 8 product IDs including final-only Batman, 12 enabled assemblies, 512 nonempty top-level stages. Pilot: 9 stages, up to 27 errors and 180 unique RGB images. Train plan: 512 stages, up to 3072 errors and 32768 unique RGB images (32 GiB raw float32 depth at 512 px). Six unit tests passed; repeated pilot plan was byte-identical. These are MPD/plan tests, not Blender or training tests.
