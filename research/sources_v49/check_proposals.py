"""One frozen, generic proposal-availability diagnostic; no training or selection.

Run GPU inference only after explicit coordination: --run-gpu. Without this flag
the script imports no model or torch module and writes nothing. Official YCB-V
train_real scene 000003 is our small development subset, not an independent test.
The comparison is oracle candidate coverage of VISIBLE-mask boxes, not LEGO
recognition, CAD-conditioned selection, assembly errors, pose or PIXIE accuracy.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
DATA = HERE/'ycbv_scene_subset'
MANIFEST = HERE/'ycbv-dev.jsonl'
OUT = HERE/'proposal-diagnostic'
PROPOSALS = RESEARCH/'proposals_v49/proposals49.py'
EXPECTED_PROPOSAL_SOURCE = '0fc6ed4fafb7636ddabc506a7427678de48f08f3a8534aa151f176079889d3ed'
IMAGE_FIELD = re.compile(r'"image"\s*:\s*("(?:\\.|[^"\\])*")')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_once(path, value):
    # Prevent an unnoticed rerun from overwriting a frozen diagnosis.
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def data_path(relative):
    path = (DATA/relative).resolve()
    if not path.is_relative_to(DATA.resolve()):
        raise ValueError('Manifest path leaves the prepared public subset')
    return path


def image_paths_only():
    """Before inference, interpret only the image field, not bbox/pose/GT fields."""
    names = set()
    with MANIFEST.open(encoding='utf-8') as stream:
        for line in stream:
            match = IMAGE_FIELD.search(line)
            if not match:
                raise ValueError('Each prepared row must provide an image path')
            name = json.loads(match.group(1))
            data_path(name)
            names.add(name)
    names = sorted(names)
    assert len(names) == 4
    assert {Path(name).parts[0] for name in names} == {'000003'}
    return names


def source_identities():
    names = [
        'proposals_v49/proposals49.py', 'proposals_v49/frozen.json',
        'vision_v46_eval/runtime46.py', 'vision_v46/model.py',
        'vision_v46/frozen.json', 'vision_v46/model.pt',
        'region_v44/selected_regions.py', 'region_v44/spatial.py',
        'region_v44/selected.json', 'region_v44/scene_balanced/scorer.pt',
        'region_v43/regions.py',
        'region_v43/common.py', 'region_v43/metric_regions.py',
        'region_v43/foreground.pt', 'region_v43/target_metric/model.pt',
        'alignment_v20/detector20.py', 'alignment_v20/view20.py',
        'alignment_v22/results/ranker.pt',
        'alignment_v22/weights/sam_vit_b_01ec64.pth',
    ]
    return {name: sha(RESEARCH/name) for name in names}


def generate():
    if OUT.exists():
        raise FileExistsError('Diagnostic output already exists; do not overwrite or retune it')
    assert sha(PROPOSALS) == EXPECTED_PROPOSAL_SOURCE
    lock = read(RESEARCH/'proposals_v49/frozen.json')
    assert lock['sources']['proposals49.py'] == EXPECTED_PROPOSAL_SOURCE
    names = image_paths_only()
    sources = source_identities()
    assert sources['alignment_v22/weights/sam_vit_b_01ec64.pth'] == lock['sam_weights_sha256']
    inputs = {name: sha(data_path(name)) for name in names}
    OUT.mkdir()
    protocol = dict(
        script_sha256=sha(Path(__file__)), sources=sources,
        manifest_sha256=sha(MANIFEST), images=inputs,
        source='BOP YCB-V official train_real; our scene-separated development subset',
        scope='4 public photos from one generic non-LEGO scene; 15 visible instances expected',
        image_field_only_parsed_before_freeze=True,
        gt_masks_read_before_freeze=False,
        baseline=dict(foreground_threshold=.5, max_candidates=20, region_input=[256, 256]),
        expanded=dict(max_candidates=60, fixed_source='proposals_v49/proposals49.py',
                      native_rgb='unaltered aspect, original <=640 pixels long edge',
                      sam_cache_location='sources_v49/proposal-diagnostic/sam-cache'),
        metric=dict(name='best candidate bbox IoU against visible-mask bbox', threshold=.5,
                    oracle_availability=True, selected_target_accuracy=False,
                    not_pixie_amodal_cad_box=True),
        used_for_training=False, used_for_policy_selection=False,
        official_test_used=False, app_applied=False)
    write_once(OUT/'protocol.json', protocol)

    # Imports and GPU allocations begin only after source/input/protocol lock.
    os.environ.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                      WANDB_MODE='disabled', DO_NOT_TRACK='1')
    sys.path.insert(0, str(RESEARCH/'vision_v46_eval'))
    import runtime46
    sys.path.insert(0, str(RESEARCH/'proposals_v49'))
    import proposals49
    import torch
    import cv2
    import numpy as np
    from PIL import Image
    assert Path(proposals49.__file__).resolve() == PROPOSALS.resolve()
    assert torch.cuda.is_available(), 'This coordinated diagnostic requires the local GPU'
    runtime46.setup(4901)
    model = runtime46.CorrectedMatching()
    # Only redirect cache storage. Frozen generator source and algorithm remain
    # untouched; source SHA and checkpoint/configuration hashing still apply.
    proposals49.HERE = OUT
    generator = proposals49.ProposalGenerator(use_sam=True)
    rows = []
    start = time.monotonic()
    for name in names:
        assert sha(data_path(name)) == inputs[name]
        native = np.asarray(Image.open(data_path(name)).convert('RGB')).copy()
        h, w = native.shape[:2]
        assert native.dtype == np.uint8 and max(h, w) <= 640
        # Preserve the existing foreground interface; SAM sees native RGB.
        small = cv2.resize(native, (256, 256))
        tensor = torch.from_numpy(small.copy()).permute(2, 0, 1)[None]
        with torch.inference_mode():
            probability = model.regions.probabilities(tensor)[0]
            baseline = model.regions.proposals(small, probability, .5)
            expanded = generator.generate(native, probability, baseline)
        assert len(baseline) <= 20 and len(expanded) <= 60
        scale = np.array([w, h, w, h], dtype=float)/256

        def boxes(proposals):
            return [(np.asarray(p['box'], dtype=float)*scale).tolist() for p in proposals]

        base_boxes, expanded_boxes = boxes(baseline), boxes(expanded)
        assert np.array_equal(np.asarray(base_boxes), np.asarray(expanded_boxes[:len(base_boxes)]))
        rows.append(dict(
            image=name, image_sha256=inputs[name], native_shape=list(native.shape),
            native_pixel_sha256=proposals49.pixel_sha256(native),
            probability_sha256=hashlib.sha256(np.ascontiguousarray(probability).tobytes()).hexdigest(),
            baseline_boxes=base_boxes, expanded_boxes=expanded_boxes,
            expanded_sources=[p.get('source', 'baseline') for p in expanded],
            generator_stats=dict(generator.last_stats),
            gt_masks_read=False))
        print('YCB-V proposal inference', len(rows), '/', len(names),
              'candidates', len(baseline), len(expanded), flush=True)
    # Verify immutable sources and inputs again before freezing all raw boxes.
    assert source_identities() == sources
    assert sha(MANIFEST) == protocol['manifest_sha256']
    assert sha(Path(__file__)) == protocol['script_sha256']
    write_once(OUT/'raw-proposals.json', dict(rows=rows, elapsed_seconds=time.monotonic()-start,
                                           gt_masks_read=False))
    write_once(OUT/'raw-proposals-frozen.json', dict(
        files={name: sha(OUT/name) for name in ['protocol.json', 'raw-proposals.json']},
        script_sha256=protocol['script_sha256'], gt_masks_read=False,
        model_training=False, policy_selection=False))
    # No RGB/CAD selection or pose estimator is used. Release all GPU objects
    # before the CPU-only answer-reading phase.
    del generator, model
    torch.cuda.empty_cache()


def score():
    import numpy as np
    from PIL import Image
    freeze = read(OUT/'raw-proposals-frozen.json')
    for name, digest in freeze['files'].items():
        assert sha(OUT/name) == digest
    assert sha(Path(__file__)) == freeze['script_sha256']
    protocol = read(OUT/'protocol.json')
    assert sha(MANIFEST) == protocol['manifest_sha256']
    predicted = {r['image']: r for r in read(OUT/'raw-proposals.json')['rows']}
    # First interpretation of instance labels and first reads of mask pixels.
    targets = [json.loads(line) for line in MANIFEST.read_text(encoding='utf-8').splitlines() if line.strip()]
    assert len(targets) == 15 and len(predicted) == 4
    assert all(r['role'] == 'dev' and r['LEGO'] is False for r in targets)
    answers = []

    def iou(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        intersection = np.maximum(0, np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2])).prod()
        union = (a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-intersection
        return float(intersection/max(1e-12, union))

    for target in targets:
        row = predicted[target['image']]
        assert sha(data_path(row['image'])) == row['image_sha256']
        mask_path = data_path(target['mask'])
        mask = np.asarray(Image.open(mask_path).convert('L')) > 0
        assert list(mask.shape) == row['native_shape'][:2] and mask.any()
        y, x = np.where(mask)
        gt = [int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)]
        assert gt == target['box_xyxy']
        answer = dict(image=target['image'], mask=target['mask'], mask_sha256=sha(mask_path),
                      object_id=target['object_id'], visible_mask_box=gt)
        for method in ['baseline', 'expanded']:
            overlaps = [iou(box, gt) for box in row[method+'_boxes']]
            answer[method+'_best_iou'] = max(overlaps, default=0.)
            answer[method+'_covered'] = answer[method+'_best_iou'] >= .5
        assert answer['expanded_best_iou']+1e-10 >= answer['baseline_best_iou']
        answers.append(answer)
    summary = {}
    for method in ['baseline', 'expanded']:
        counts = [len(row[method+'_boxes']) for row in predicted.values()]
        covered = sum(row[method+'_covered'] for row in answers)
        summary[method] = dict(covered_instances=covered, total_visible_instances=15,
                              candidate_coverage_iou50=covered/15,
                              mean_best_iou=float(np.mean([r[method+'_best_iou'] for r in answers])),
                              mean_candidates=float(np.mean(counts)), max_candidates=max(counts))
    result = dict(
        summary=summary, instances=answers, frames=4, scenes=1,
        raw_freeze_sha256=sha(OUT/'raw-proposals-frozen.json'),
        metric='Oracle availability of a candidate overlapping a visible-mask bbox',
        limitations=['One small development scene from official training data',
                     'Generic household objects, not LEGO assembly errors',
                     'Visible-mask boxes differ from PIXIE amodal CAD projected boxes',
                     'More proposals cannot establish correct target selection or lower false positives'],
        gt_read_only_after_all_raw_boxes_frozen=True, used_for_training=False,
        used_for_policy_selection=False, selected_target_accuracy=False,
        pose_accuracy=False, app_applied=False, official_test_used=False)
    write_once(OUT/'coverage.json', result)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run-gpu', action='store_true', help='Use only after root GPU coordination signal')
    mode.add_argument('--score-only', action='store_true', help='CPU scoring of already frozen raw boxes')
    args = parser.parse_args()
    if args.run_gpu:
        generate()
        score()
    elif args.score_only:
        score()
    else:
        print('Prepared only. GPU inference requires the coordinated --run-gpu flag. No work executed.')
