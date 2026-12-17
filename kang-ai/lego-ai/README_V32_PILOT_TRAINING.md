V3.2 restricted-angle pilot training

Additive package: training/v32_pilot contains a copy of the V3.1 feature/MLP helpers, not changes to previous training scripts. Run from project root.

Mac preflight (NumPy/Pillow only):
  python3 training/v32_pilot/train.py --validate-only
Server (existing model cache, Python 3.9, existing GPU setup; no package upgrades):
  source scripts/setup_gpu.sh
  export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)"
  USE_TF=0 USE_TORCH=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -u training/v32_pilot/train.py --batch-size 4 --epochs 100

Requires dataset/v3_render/pilot_v32 and results/v32_canonical/pilot_v32_canonical.json. A complete matched manifest and render report must agree. All four conditions share matched sample IDs, outer product holdout and inner stage holdout. The four conditions are angle caps, not exactly fixed degrees for every capture. DINOv3 model revision is same as V3.1, local cache only. Query-only/reference-aware ridge and MLP, ROI-only ridge using 2-patch padded union of new normal reference instance masks. ROI direct/local 95th-percentile ranking and full-grid query patch AUC evaluated without fitting; correction masks only used to evaluate patch AUC. ROI coordinates are approximated by reference grid, not true query geometry. Secondary known-stage capture holdout (ridge only) can share error states, not an unseen-error or real-photo test. Metrics are for matched observable samples; report keeps coverage of excluded pairs. If a fold lacks a training class, fails rather than using held-out data. No trained model export; pilot model selection only.

Outputs results/v32_pilot/report.json and summary.csv. Report includes epoch histories, selected epoch, train/val/outer metrics, predictions, ROI rankings and render coverage. --ridge-only skips MLP. --output chooses alternate report path. Full run needs actual server CUDA and DINOv3 cache; only synthetic CPU tests and actual canonical JSON hash verified in author environment.
