"""Fixed v47 vs expanded/context v49 inference before any pose-answer access."""
from pathlib import Path
import hashlib
import json
import multiprocessing
import argparse
import sys
import time

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(candidate_name='proposals_v49'):
    assert not (HERE/'predictions-frozen.json').exists()
    candidate_root = (RESEARCH/candidate_name).resolve()
    assert candidate_root.is_relative_to(RESEARCH.resolve())
    assert candidate_root.name in ['proposals_v49', 'proposals_v49_native']
    freeze_path = candidate_root/'frozen.json'
    freeze = read(freeze_path)
    frozen_hash = sha(freeze_path)
    selection_lock = read(HERE/'selection-frozen.json')
    assert sha(HERE/'evaluation-selection.json') == selection_lock['selection_sha256']
    for name, digest in freeze.get('sources', {}).items():
        source = (candidate_root/name).resolve()
        assert source.is_relative_to(candidate_root) and sha(source) == digest
    previous = RESEARCH/'target_v48_eval'
    previous_lock = read(previous/'predictions-frozen.json')
    for name, digest in previous_lock['files'].items():
        assert sha(previous/name) == digest
    write(HERE/'inference-lock.json', dict(
        model_freeze_path=freeze_path.relative_to(RESEARCH).as_posix(),
        model_freeze_sha256=frozen_hash,
        selection_freeze_sha256=sha(HERE/'selection-frozen.json'),
        old_predictions_sha256=sha(previous/'predictions.json'),
        script_sha256=sha(Path(__file__)), answers_read=False,
        policy_changed_using_test=False, app_applied=False))
    # GPU/model imports start only after model, policy and evaluation identities
    # have been fixed. This program never opens pose ground-truth files.
    sys.path.insert(0, str(candidate_root))
    import runtime49
    import torch
    import numpy as np
    import cv2
    from PIL import Image
    sys.path.insert(0, str(RESEARCH/'resources_v42'))
    import runtime
    import pandas as pd
    from megapose.datasets.object_dataset import RigidObject, RigidObjectDataset
    from megapose.inference.utils import load_pose_models
    from megapose.inference.pose_estimator import PoseEstimator
    from megapose.inference.types import ObservationTensor
    from megapose.utils.tensor_collection import PandasTensorCollection
    from acquire import acquire

    if hasattr(runtime49, 'setup'):
        runtime49.setup(4901)
    else:
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        torch.manual_seed(4901)
        np.random.seed(4901)
    started = time.monotonic()
    old = read(previous/'predictions.json')['rows']
    assert len(old) == 80
    geometry = {r['model']: {key: r[key] for key in ['center', 'diameter']} for r in old}
    fresh = acquire(freeze_path)
    cases = [dict(r, scope='previous80') for r in old] + [dict(r, **geometry[r['model']]) for r in fresh]
    model = runtime49.ProposalMatcher49(load_policy=True)
    keys = sorted(geometry)
    for key in keys:
        paths = [RESEARCH/'resources_v42/cache'/key/'templates'/f'{i:03d}-0.png' for i in range(72)]
        model.bank(key, paths)
    objects = RigidObjectDataset([RigidObject(key,
        RESEARCH/f'external_v18/public/pixie/dataset/{key}/{key}.obj', mesh_units='m') for key in keys])
    coarse, refiner, _ = load_pose_models('coarse-rgb-906902141', 'refiner-rgb-653307694', objects,
        True, dict(n_workers=1, preload_cache=False), RESEARCH/'resources_v42/models')
    pose = PoseEstimator(refiner, coarse, bsz_images=16).cuda().eval()
    results = []
    reused = inferred = reproduced = 0
    max_cosine_difference = 0.

    def estimate(image, intrinsic, key, box):
        detections = PandasTensorCollection(
            infos=pd.DataFrame([dict(label=key, batch_im_id=0, instance_id=0, score=1.)]),
            bboxes=torch.tensor([box], dtype=torch.float32)).cuda()
        observation = ObservationTensor.from_numpy(image, None, intrinsic).cuda()
        prediction, _ = pose.run_inference_pipeline(observation, detections,
            n_refiner_iterations=5, n_pose_hypotheses=1)
        matrix = prediction.poses[0].cpu().tolist()
        assert np.isfinite(matrix).all()
        return matrix

    def scores_array(values):
        if torch.is_tensor(values):
            values = values.detach().float().cpu().numpy()
        result = np.asarray(values, dtype=float)
        assert result.ndim == 1 and np.isfinite(result).all()
        return result

    try:
        for row in cases:
            assert sha(freeze_path) == frozen_hash
            image = np.array(Image.open(RESEARCH/row['image']).convert('RGB'))
            h, w = image.shape[:2]
            small = cv2.resize(image, (256, 256))
            image_tensor = torch.from_numpy(small.copy()).permute(2, 0, 1)[None]
            probability = model.regions.probabilities(image_tensor)[0]
            base_proposals = model.regions.proposals(small, probability, .5)
            analysis = model.analyze(image, base_proposals, probability, row['model'])
            expanded = analysis['proposals']
            scale = np.array([w, h, w, h])/256
            base_boxes = [(np.asarray(p['box'])*scale).tolist() for p in base_proposals]
            boxes = [(np.asarray(p['box'])*scale).tolist() for p in expanded]
            baseline_scores = scores_array(analysis['baseline_scores'])
            candidate_scores = scores_array(analysis['scores'])
            assert len(baseline_scores) == len(base_boxes) and len(candidate_scores) == len(boxes)
            baseline_index = analysis['baseline_index']
            candidate_index = analysis['index']
            baseline_index = None if baseline_index is None else int(baseline_index)
            candidate_index = None if candidate_index is None else int(candidate_index)
            assert baseline_index is None or candidate_index is not None
            baseline_box = None if baseline_index is None else base_boxes[baseline_index]
            # Baseline candidates must remain represented in the expanded set.
            for box in base_boxes:
                assert any(np.allclose(box, b, rtol=0, atol=1e-6) for b in boxes)
            if row['scope'] == 'previous80':
                assert len(base_boxes) == len(row['candidates'])
                for a, b in zip(base_boxes, row['candidates']):
                    assert np.allclose(a, b, rtol=0, atol=1e-6)
                if len(baseline_scores):
                    difference = float(np.max(np.abs(baseline_scores-np.array(row['v47_scores']))))
                    assert difference < 1e-4, difference
                    max_cosine_difference = max(max_cosine_difference, difference)
                assert (baseline_box is None) == (row['v47_bbox'] is None)
                if baseline_box is not None:
                    assert np.allclose(baseline_box, row['v47_bbox'], rtol=0, atol=1e-6)
                reproduced += 1
            cache = []
            if row['scope'] == 'previous80':
                for method in ['v47', 'v48']:
                    b, p = row[method+'_bbox'], row[method+'_pose']
                    if b is not None and p is not None:
                        cache.append((b, p, method))
            result = {key: row[key] for key in ['id', 'model', 'scope', 'source', 'image',
                                               'intrinsic', 'center', 'diameter']}
            result.update(baseline_candidates=base_boxes, candidates=boxes,
                          proposal_sources=[str(p.get('source', 'baseline')) for p in expanded],
                          v47_scores=baseline_scores.tolist(), v49_scores=candidate_scores.tolist(),
                          baseline_index=baseline_index, candidate_index=candidate_index,
                          raw_candidate_count=int(analysis['raw_candidate_count']),
                          v49_scores_semantics='raw context CNN rank before gate/margin; final index may fall back to baseline',
                          can_advance=False)
            for method, chosen, choices in [('v47', baseline_index, base_boxes),
                                             ('v49', candidate_index, boxes)]:
                box = None if chosen is None else choices[chosen]
                matrix = origin = None
                if box is not None:
                    matches = [(p, origin) for b, p, origin in cache
                               if np.allclose(b, box, rtol=0, atol=1e-6)]
                    if matches:
                        matrix, origin = matches[0]
                        reused += 1
                    else:
                        matrix = estimate(image, np.asarray(row['intrinsic']), row['model'], box)
                        origin = 'new_inference'
                        cache.append((box, matrix, method))
                        inferred += 1
                result[method+'_bbox'] = box
                result[method+'_pose'] = matrix
                result[method+'_pose_origin'] = origin
            results.append(result)
            write(HERE/'predictions.json', dict(rows=results))
            print('v49 frozen evaluation', len(results), '/', len(cases), row['id'],
                  'proposals', len(base_boxes), '->', len(boxes),
                  'accepted', baseline_index is not None, candidate_index is not None, flush=True)
    finally:
        pose.coarse_model.renderer.stop()
    write(HERE/'inference-summary.json', dict(
        count=len(results), baseline_reproduction_count=reproduced,
        max_baseline_cosine_difference=max_cosine_difference,
        cached_pose_uses=reused, new_pose_inferences=inferred,
        elapsed_seconds=time.monotonic()-started, answers_read=False,
        test_used_for_training=False, app_applied=False))
    write(HERE/'predictions-frozen.json', dict(
        files={name: sha(HERE/name) for name in [
            'predictions.json', 'inference-lock.json', 'inference-summary.json', 'compare.py',
            'acquire.py', 'evaluate.py', 'eval-acquisition.json', 'evaluation-selection.json']},
        model_freeze_path=freeze_path.relative_to(RESEARCH).as_posix(),
        model_freeze_sha256=frozen_hash, answers_read=False, app_applied=False))


if __name__ == '__main__':
    try:
        parser = argparse.ArgumentParser()
        parser.add_argument('--candidate', choices=['proposals_v49', 'proposals_v49_native'],
                            default='proposals_v49')
        args = parser.parse_args()
        main(args.candidate)
    finally:
        for child in multiprocessing.active_children():
            child.terminate()
            child.join(timeout=5)
