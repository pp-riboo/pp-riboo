# Full V3.2 dataset — 9 assemblies / 312 MPD stages

This package is additive (`scripts/v32_full/`). It does not overwrite the existing Pilot or V2/V3 results. It generates the full dataset in a separate server directory, using the already installed Blender 4.2.1 and BlenderProc 2.8.0. No package upgrade or administrator access is required. It is not the training code.

## Mac (existing lego-ai project)

```bash
cd ~/Desktop/P_project/lego-ai
unzip -n ~/Downloads/lego_v32_full_generation.zip
python3 scripts/v32_full/pack.py
ssh gpuuser@gpu.example.org 'mkdir -p ~/lego-ai/v32_full_work'
rsync -avh --progress --partial v32_full_inputs.tar gpuuser@gpu.example.org:~/lego-ai/v32_full_work/
```

The archive includes existing MPDs, LDraw, Shadow and installed ImportLDraw add-on; no prior rendered images, checkpoints or virtual environments are copied. `pack.py` checks all 312 stages and refuses to overwrite an existing archive. It can be given `--addon-dir`, `--blender`, or `--output` if paths differ. Use `Ctrl+T` on macOS to see tar status when supported.

## Server

```bash
cd ~/lego-ai
source scripts/setup_gpu.sh
export PATH="$HOME/.local/bin:$PATH"
cd v32_full_work
tar -xf v32_full_inputs.tar
set -o pipefail
python3 -u scripts/v32_full/generate.py 2>&1 | tee -a full_generation.log
```

The pipeline automatically checks Blender/BlenderProc versions, the transferred ImportLDraw add-on, and the authorized physical GPU 1 UUID and PCI address 02:00; no other GPU is permitted. Generation uses one normal BLEND per stage. Candidate error MPDs and labels are still saved by the geometry generator; error images are made by applying the candidate label to the verified normal BLEND instance(s) in memory. RGB, clean RGB, instance and object masks, depth, camera matrices, label and correction masks are retained. Four camera perturbation magnitudes (1.25, 2.5, 3.75, 5 degrees) use independently seeded directions and environments. The normal and corresponding error query share their environment and camera; the reference uses an independent environment. A single best primary normal-only camera is selected automatically, even when some new parts are not visible; partial coverage is reported, not represented as human-approved. Error generation tries new parts first with the existing bounded earlier-part fallback and records target origin. Only candidate-passed labels are rendered; images with insufficient evidence are separated by quality status, not relabelled as normal.

Theoretical maximum: 1,248 references + 1,248 normal queries + 7,488 error queries = 9,984 RGB images, with 2,184 planned normal/error states. Actual output will be lower when valid distinct errors cannot be constructed or verified. Every one of the 312 stages is planned/attempted. A PASS indicates successful processing, not that every planned error exists, AI accuracy, or physical validation. An INCOMPLETE report preserves the successful outputs and explicitly records failures; full training manifests are withheld until all stages finish successfully. Incomplete manifests have distinct filenames.

Output: `dataset/v3_render/full_v32_312/`; final report: `dataset/v3_render/full_v32_312/reports/report.json`; temporary progress report: `.../reports/progress.json` during rendering. Geometry stage progress and errors are under `runs/v3_geometry/full_v32_312/`. To resume after an interruption, use the same generate command from the same server working directory, with the same code, libraries and configuration. Completed outputs are hash-verified and skipped. Do not rerun the extraction or delete the geometry workspace for a resume. The implementation still launches separate BlenderProc processes per state; it does not yet implement a persistent worker across states.

Suggested split (not yet trained): product groups 31048, 31066, 31157, 31161 train; 31153 validation. 21005 and 31039 are reserved outside this 9-model generation scope. Product group split prevents closely related alternative builds crossing folds.

## Validation performed

- Real source MPD inspection and all 312 cumulative part-parse stages passed in the development container before packaging.
- Seven isolated plan, camera, transform and mock GPU guard unit tests passed (`python3 scripts/v32_full/test_full.py`).
- No access to the user's live Mac or school server. Linux ImportLDraw portability, actual geometry collision checks, matched BLEND conversions and GPU-rendered outputs of this full workflow have not been verified here. The run performs these checks locally and records any failed stages.
