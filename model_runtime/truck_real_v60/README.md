# 31146 real-photo model v60 — experimental

This is an **offline inference bundle**, including the frozen DINOv2 ViT-S/14-registers backbone and four trained adapter/classifier states (two LoRA runs and two frozen-feature baselines). It contains no training photos, image features, original file names, optimizer state, local paths, or machine identifiers.

The model is NOT approved for automatic assembly judgement. Internal holdout: LoRA detected 6/16 erroneous photos and falsely flagged 27/37 normal photos. It cannot identify a missing part, infer the manual step, or align an AR overlay. All app responses are `uncertain`, `can_advance=false`, with no invented correction. Scores are uncalibrated. The reused same-build error holdout is not an independent acquisition.

## Run independently

Install Python dependencies in your own virtual environment, then run from this directory:

```powershell
python -m pip install -r requirements.txt
python infer.py self-test --device cpu
python infer.py assist --image "your-photo.jpg" --output result.json
```

For CUDA, install the PyTorch 2.6 CUDA 12.4 build appropriate for your system, then the remaining requirements. Both CPU and CUDA paths are supported. Model loading uses `weights_only=True` and verifies SHA256. The crop is specific to the captured desk setup and may fail on other backgrounds. No network connection is needed after dependencies are installed.

## Connect to the project server

Extract this `truck-real-v60` directory into the repository's `models/` directory, so `models/truck-real-v60/infer.py` exists. Prepare a Python runtime at `.venv-gpu` with the dependencies above, or set `PHOTO_PYTHON` to its executable. Install `server/requirements.txt` in the server environment.

```powershell
$env:ENABLE_GUIDE_ASSIST="true"
$env:PYTHONPATH=(Resolve-Path server).Path
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

POST an image to `/v1/guide-assist` with `model_key=truck31146-real-review` and `input_origin=gallery`. The Unity developer tool exposes this review path. Other app tasks require their own model bundles; this release does not contain all historical research checkpoints or all guide media. Images are temporary request inputs, not retained by the inference bundle.

## License and provenance

DINOv2 backbone and included source subset: Meta Platforms, Inc. and affiliates, Apache 2.0. See `LICENSE-DINOv2.txt` and `MODEL_CARD-DINOv2.md`. The upstream revision and original checkpoint digest are in `model.json`. The backbone was reserialized as a plain tensor dictionary; the adapters contain only LoRA/head tensors from the local v60 training. Source inference modules are separated from the original training folder to remove private-data dependencies.

The project-specific code and learned adapters have no separately selected open-source license yet; public access does not grant an additional license. This bundle is distributed for inspection of this prototype. LEGO is a trademark of the LEGO Group; this is not an official LEGO product.
