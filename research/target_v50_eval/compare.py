"""Frozen v47/v49/v50 inference; never reads evaluation pose answers."""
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


def main(candidate_name='target_v50_calibrated'):
    assert not (HERE/'predictions-frozen.json').exists()
    assert candidate_name in ['target_v50', 'target_v50_calibrated']
    candidate_root = (RESEARCH/candidate_name).resolve()
    assert candidate_root.is_relative_to(RESEARCH.resolve())
    freeze_path = candidate_root/'frozen.json'
    freeze = read(freeze_path)
    frozen_hash = sha(freeze_path)
    decision_path = RESEARCH/'target_v50/selected.json'
    decision = read(decision_path)
    decision_hash = sha(decision_path)
    assert decision['selected'] == candidate_name
    assert decision['selected_before_test'] is True and decision['app_applied'] is False
    for name, attempt in decision['attempts'].items():
        assert name in ['target_v50', 'target_v50_calibrated']
        assert sha(RESEARCH/name/'frozen.json') == attempt['freeze_sha256']
    assert decision['attempts'][candidate_name]['freeze_sha256'] == frozen_hash
    selection_lock = read(HERE/'selection-frozen.json')
    assert sha(HERE/'evaluation-selection.json') == selection_lock['selection_sha256']
    assert freeze['evaluation_selection_sha256'] == sha(HERE/'selection-frozen.json')
    for name, digest in freeze.get('sources', {}).items():
        source = (candidate_root/name).resolve()
        assert source.is_relative_to(RESEARCH.resolve()) and sha(source) == digest
    previous = RESEARCH/'proposals_v49_eval'
    previous_lock = read(previous/'predictions-frozen.json')
    for name, digest in previous_lock['files'].items():
        assert sha(previous/name) == digest
    reference_freeze = RESEARCH/'proposals_v49_native/frozen.json'
    reference_hash = sha(reference_freeze)
    assert previous_lock['model_freeze_sha256'] == reference_hash
    write(HERE/'inference-lock.json', dict(model_freeze_path=freeze_path.relative_to(RESEARCH).as_posix(),
        model_freeze_sha256=frozen_hash, selection_freeze_sha256=sha(HERE/'selection-frozen.json'),
        variant_selection_path=decision_path.relative_to(RESEARCH).as_posix(),
        variant_selection_sha256=decision_hash, candidate_name=candidate_name,
        old_predictions_sha256=sha(previous/'predictions.json'), reference_freeze_sha256=reference_hash,
        script_sha256=sha(Path(__file__)), answers_read=False, policy_changed_using_test=False, app_applied=False))
    # Import frozen code only after both inference configurations are recorded.
    sys.path.insert(0, str(RESEARCH/'proposals_v49_native'))
    import runtime49
    sys.path.insert(0, str(candidate_root))
    import runtime50
    assert Path(runtime50.__file__).resolve() == (candidate_root/'runtime50.py').resolve()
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
    runtime49.setup(5001)
    started = time.monotonic()
    old = read(previous/'predictions.json')['rows']
    assert len(old) == 96
    geometry = {row['model']: {key: row[key] for key in ['center', 'diameter']} for row in old}
    fresh = acquire(freeze_path)
    cases = [dict(row, scope='previous96') for row in old] + [dict(row, **geometry[row['model']]) for row in fresh]
    input_hashes = {row['image']: sha(RESEARCH/row['image']) for row in cases}
    pose_root = RESEARCH/'resources_v42'
    for name, digest in read(pose_root/'pose-frozen.json')['files'].items():
        if name.startswith('models/'):
            assert sha(pose_root/name) == digest
            input_hashes['resources_v42/'+name] = digest
    for name, digest in read(pose_root/'runtime-manifest.json')['files'].items():
        assert sha(pose_root/name) == digest
        input_hashes['resources_v42/'+name] = digest
    for key in sorted(geometry):
        paths = [RESEARCH/f'external_v18/public/pixie/dataset/{key}/{key}.obj',
                 pose_root/'sources'/f'{key}-calibration.json']
        paths += [pose_root/'cache'/key/'templates'/f'{i:03d}-0.png' for i in range(72)]
        for path in paths:
            input_hashes[path.relative_to(RESEARCH).as_posix()] = sha(path)
    write(HERE/'inference-inputs.json', dict(files=input_hashes,
        pose_configuration=dict(coarse='coarse-rgb-906902141', refiner='refiner-rgb-653307694',
                                n_pose_hypotheses=1, n_refiner_iterations=5),
        old_pose_cache_scope='same frozen prior row RGB/K/model and exactly matching box',
        answers_read=False))
    reference = runtime49.ProposalMatcher49(load_policy=True)
    model = runtime50.ProposalMatcher50()
    keys = sorted(geometry)
    for key in keys:
        paths = [RESEARCH/'resources_v42/cache'/key/'templates'/f'{i:03d}-0.png' for i in range(72)]
        reference.bank(key, paths)
        model.bank(key, paths)
    objects = RigidObjectDataset([RigidObject(key,
        RESEARCH/f'external_v18/public/pixie/dataset/{key}/{key}.obj', mesh_units='m') for key in keys])
    coarse, refiner, _ = load_pose_models('coarse-rgb-906902141', 'refiner-rgb-653307694', objects,
        True, dict(n_workers=1, preload_cache=False), RESEARCH/'resources_v42/models')
    pose = PoseEstimator(refiner, coarse, bsz_images=16).cuda().eval()
    results = []
    reused = inferred = reproduced = 0
    maximum_differences = dict(v47=0., v49=0.)

    def estimate(image, intrinsic, key, box):
        detections = PandasTensorCollection(infos=pd.DataFrame([
            dict(label=key, batch_im_id=0, instance_id=0, score=1.)]),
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

    def index_or_none(value, count):
        if value is None:
            return None
        result = int(value)
        assert result == value and 0 <= result < count
        return result

    try:
        for row in cases:
            assert sha(freeze_path) == frozen_hash and sha(reference_freeze) == reference_hash
            assert sha(decision_path) == decision_hash
            image_path = RESEARCH/row['image']
            assert sha(image_path) == input_hashes[row['image']]
            image = np.array(Image.open(image_path).convert('RGB'))
            h, w = image.shape[:2]
            assert max(h, w) == 640
            small = cv2.resize(image, (256, 256))
            tensor = torch.from_numpy(small.copy()).permute(2, 0, 1)[None]
            probability = reference.regions.probabilities(tensor)[0]
            base = reference.regions.proposals(small, probability, .5)
            baseline = reference.analyze(image, base, probability, row['model'])
            candidate = model.analyze(image, base, probability, row['model'])
            scale = np.array([w, h, w, h])/256
            base_boxes = [(np.asarray(p['box'])*scale).tolist() for p in base]
            boxes = [(np.asarray(p['box'])*scale).tolist() for p in baseline['proposals']]
            new_boxes = [(np.asarray(p['box'])*scale).tolist() for p in candidate['proposals']]
            assert len(boxes) == len(new_boxes) <= 60
            assert len(base_boxes) <= 20
            for a, b in zip(boxes, new_boxes):
                assert np.allclose(a, b, rtol=0, atol=1e-6), 'v49/v50 must rank identical candidate boxes'
            all_scores = dict(v47=scores_array(baseline['baseline_scores']),
                              v49=scores_array(baseline['scores']), v50=scores_array(candidate['scores']))
            choices = dict(v47=base_boxes, v49=boxes, v50=boxes)
            selected = dict(v47=index_or_none(baseline['baseline_index'], len(base_boxes)),
                            v49=index_or_none(baseline['index'], len(boxes)),
                            v50=index_or_none(candidate['index'], len(boxes)))
            for method in all_scores:
                assert len(all_scores[method]) == len(choices[method])
            # The baseline prefix remains exactly represented in the common budget.
            assert np.array_equal(np.asarray(base_boxes), np.asarray(boxes[:len(base_boxes)]))
            if row['scope'] == 'previous96':
                for actual, prior in [(base_boxes, row['baseline_candidates']), (boxes, row['candidates'])]:
                    assert len(actual) == len(prior)
                    assert np.allclose(actual, prior, rtol=0, atol=1e-6)
                for method in ['v47', 'v49']:
                    if len(all_scores[method]):
                        difference = float(np.max(np.abs(all_scores[method]-np.asarray(row[method+'_scores']))))
                        assert difference < 1e-4, (method, difference)
                        maximum_differences[method] = max(maximum_differences[method], difference)
                    box = None if selected[method] is None else choices[method][selected[method]]
                    assert (box is None) == (row[method+'_bbox'] is None)
                    if box is not None:
                        assert np.allclose(box, row[method+'_bbox'], rtol=0, atol=1e-6)
                reproduced += 1
            # Cache is per same image/model/K; a previous or newly computed pose
            # is reused only for exactly matching boxes, never across frames.
            cache = []
            if row['scope'] == 'previous96':
                for method in ['v47', 'v49']:
                    box, matrix = row[method+'_bbox'], row[method+'_pose']
                    if box is not None and matrix is not None:
                        cache.append((box, matrix, 'prior_'+method))
            result = {key: row[key] for key in ['id', 'model', 'scope', 'source', 'image',
                                               'intrinsic', 'center', 'diameter']}
            result.update(image_sha256=sha(image_path), baseline_candidates=base_boxes, candidates=boxes,
                          proposal_sources=[str(p.get('source', 'baseline')) for p in baseline['proposals']],
                          same_expanded_candidates=True, can_advance=False)
            for method in ['v47', 'v49', 'v50']:
                result[method+'_scores'] = all_scores[method].tolist()
                result[method+'_index'] = selected[method]
                box = None if selected[method] is None else choices[method][selected[method]]
                matrix = origin = None
                if box is not None:
                    matches = [(matrix, origin) for old_box, matrix, origin in cache
                               if np.allclose(old_box, box, rtol=0, atol=1e-6)]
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
            print('v50 frozen evaluation', len(results), '/', len(cases), row['id'],
                  'candidates', len(base_boxes), '/', len(boxes),
                  'accepted', *(selected[method] is not None for method in ['v47', 'v49', 'v50']), flush=True)
    finally:
        pose.coarse_model.renderer.stop()
    assert len(results) == 112
    write(HERE/'inference-summary.json', dict(count=len(results), baseline_reproduction_count=reproduced,
        max_cosine_difference=maximum_differences, identical_expanded_candidates=True,
        cached_pose_uses=reused, new_pose_inferences=inferred, elapsed_seconds=time.monotonic()-started,
        answers_read=False, test_used_for_training=False, app_applied=False))
    write(HERE/'predictions-frozen.json', dict(files={name: sha(HERE/name) for name in [
        'predictions.json', 'inference-lock.json', 'inference-summary.json', 'compare.py', 'acquire.py',
        'evaluate.py', 'eval-acquisition.json', 'evaluation-selection.json', 'inference-inputs.json']},
        model_freeze_path=freeze_path.relative_to(RESEARCH).as_posix(), model_freeze_sha256=frozen_hash,
        variant_selection_path=decision_path.relative_to(RESEARCH).as_posix(),
        variant_selection_sha256=decision_hash,
        reference_freeze_sha256=reference_hash, answers_read=False, app_applied=False))


if __name__ == '__main__':
    try:
        parser = argparse.ArgumentParser()
        parser.add_argument('--candidate', choices=['target_v50', 'target_v50_calibrated'],
                            default='target_v50_calibrated')
        args = parser.parse_args()
        main(args.candidate)
    finally:
        for child in multiprocessing.active_children():
            child.terminate()
            child.join(timeout=5)
