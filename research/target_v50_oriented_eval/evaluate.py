"""Posthoc display/provider-K scoring; same previously known GT, after new freeze."""
from pathlib import Path
import hashlib
import json
import sys
import urllib.request

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    freeze = read(HERE/'predictions-frozen.json')
    for name, digest in freeze['files'].items():
        assert sha(HERE/name) == digest
    model_freeze = (RESEARCH/freeze['model_freeze_path']).resolve()
    assert model_freeze.is_relative_to(RESEARCH.resolve())
    assert sha(model_freeze) == freeze['model_freeze_sha256']
    decision_path = (RESEARCH/freeze['variant_selection_path']).resolve()
    assert decision_path == (RESEARCH/'target_v50/selected.json').resolve()
    assert sha(decision_path) == freeze['variant_selection_sha256']
    import numpy as np
    import cv2
    from PIL import Image, ImageDraw
    sys.path.insert(0, str(RESEARCH/'resources_v42'))
    import runtime
    import trimesh

    def overlap(a, b):
        if a is None or b is None:
            return 0.
        a, b = np.asarray(a), np.asarray(b)
        intersection = np.maximum(np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2]), 0).prod()
        return float(intersection/max(float((a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-intersection), 1e-9))

    tree = read(RESEARCH/'external_v18/source/PIXIE-dataset-tree.json')
    index = {r['path']: r for r in tree['tree']}
    rows = read(HERE/'predictions.json')['rows']
    assert len(rows) == 112
    assert all(row['same_expanded_candidates'] for row in rows)
    answers = HERE/'answers'
    answers.mkdir(exist_ok=True)
    meshes, records, tiles, used_answers = {}, [], {}, []
    for row in rows:
        assert sha(model_freeze) == freeze['model_freeze_sha256']
        source = row['source'].removeprefix('public/pixie/').replace('/data/', '/gt/')
        source = str(Path(source).with_suffix('.json')).replace('\\', '/')
        candidates = [RESEARCH/folder/'answers'/(row['id']+'.json') for folder in
                      ['region_v43', 'confidence_v45', 'vision_v46_eval', 'target_v48_eval', 'proposals_v49_eval', 'target_v50_eval']]
        candidates.append(answers/(row['id']+'.json'))
        answer = next((p for p in candidates if p.exists()), None)
        if answer is None:
            answer = candidates[-1]
            with urllib.request.urlopen(
                    f'https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/{tree["sha"]}/{source}',
                    timeout=60) as response:
                blob = response.read(200_000)
            assert hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest() == index[source]['sha']
            answer.write_bytes(blob)
        # Check also reused local answers against pinned official source bytes.
        blob = answer.read_bytes()
        assert hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest() == index[source]['sha']
        gt = json.loads(blob)
        used_answers.append(dict(id=row['id'], source=source, sha256=sha(answer),
                                 local_path=answer.relative_to(RESEARCH).as_posix()))
        rotation = cv2.Rodrigues(np.array(gt['rvec']))[0]
        translation = np.array(gt['tvec'])
        intrinsic = np.array(row['intrinsic'])
        if row['model'] not in meshes:
            vertices = np.asarray(trimesh.load(RESEARCH/f'external_v18/public/pixie/dataset/{row["model"]}/{row["model"]}.obj',
                                               force='mesh', process=False).vertices)
            meshes[row['model']] = vertices[::max(1, len(vertices)//2500)]
        vertices = meshes[row['model']]

        def project(R, t):
            camera = vertices@R.T+t
            pixels = camera@intrinsic.T
            return pixels[:, :2]/pixels[:, 2:], camera[:, 2] > 0

        truth_pixels, valid = project(rotation, translation)
        truth = np.r_[truth_pixels[valid].min(0), truth_pixels[valid].max(0)]
        record = dict(id=row['id'], scope=row['scope'], model=row['model'],
                      exif_orientation=row['exif_orientation'],
                      metadata_orientation_unchanged=row['metadata_orientation_unchanged'],
                      baseline_best_proposal_iou=max([overlap(b, truth) for b in row['baseline_candidates']] or [0.]),
                      best_proposal_iou=max([overlap(b, truth) for b in row['candidates']] or [0.]),
                      baseline_candidate_count=len(row['baseline_candidates']),
                      candidate_count=len(row['candidates']))
        record['good_candidate_sources'] = sorted({source for box, source in
            zip(row['candidates'], row['proposal_sources']) if overlap(box, truth) >= .5})
        for method in ['v47', 'v49', 'v50']:
            boxes = row['baseline_candidates'] if method == 'v47' else row['candidates']
            scores = row[method+'_scores']
            assert len(scores) == len(boxes)
            top = int(np.argmax(scores)) if scores else None
            box, pose = row[method+'_bbox'], row[method+'_pose']
            metric = dict(iou=overlap(box, truth), abstained=box is None,
                          top_iou=overlap(None if top is None else boxes[top], truth),
                          pose_success=False, pixel_success=False)
            if pose is not None:
                pose = np.asarray(pose)
                angle = float(np.degrees(np.arccos(np.clip((np.trace(pose[:3, :3]@rotation.T)-1)/2, -1, 1))))
                distance = float(np.linalg.norm(pose[:3, 3]-translation)/row['diameter'])
                pixels, visible = project(pose[:3, :3], pose[:3, 3])
                pixel_error = float(np.linalg.norm(pixels-truth_pixels, axis=1).mean()) if (visible & valid).all() else None
                metric.update(rotation=angle, translation=distance,
                              pose_success=angle <= 10 and distance <= .1,
                              pixel_success=pixel_error is not None and pixel_error <= 5)
            record[method] = metric
        records.append(record)
        image = np.array(Image.open(RESEARCH/row['image']).convert('RGB'))
        assert sha(RESEARCH/row['image']) == row['image_sha256']
        for box, color in [(truth, (20, 220, 60)), (row['v49_bbox'], (240, 70, 70)),
                           (row['v50_bbox'], (20, 180, 255))]:
            if box is not None:
                cv2.rectangle(image, tuple(np.round(box[:2]).astype(int)),
                              tuple(np.round(box[2:]).astype(int)), color, 2)
        tile = Image.fromarray(image).resize((384, 256))
        draw = ImageDraw.Draw(tile)
        draw.rectangle((0, 0, 384, 36), fill='white')
        draw.text((3, 2), row['id'], fill='black')
        draw.text((3, 17), f'ROI {record["v49"]["iou"]:.2f} -> {record["v50"]["iou"]:.2f}; pose {int(record["v50"]["pose_success"])}', fill='black')
        tiles.setdefault(row['scope'], []).append(tile)

    def summarize(selected):
        result = {}
        for method in ['v47', 'v49', 'v50']:
            metrics = [r[method] for r in selected]
            result[method] = dict(count=len(metrics), mean_iou=float(np.mean([m['iou'] for m in metrics])),
                correct=sum(m['iou'] >= .5 for m in metrics),
                wrong_accepted=sum(not m['abstained'] and m['iou'] < .5 for m in metrics),
                abstained=sum(m['abstained'] for m in metrics),
                pose_success=sum(m['pose_success'] for m in metrics),
                pixel_success=sum(m['pixel_success'] for m in metrics),
                top_correct=sum(m['top_iou'] >= .5 for m in metrics))
        result['proposals'] = dict(
            baseline_good=sum(r['baseline_best_proposal_iou'] >= .5 for r in selected),
            expanded_good=sum(r['best_proposal_iou'] >= .5 for r in selected),
            newly_available=sum(r['baseline_best_proposal_iou'] < .5 <= r['best_proposal_iou'] for r in selected),
            lost_good=sum(r['best_proposal_iou'] < .5 <= r['baseline_best_proposal_iou'] for r in selected),
            baseline_mean_count=float(np.mean([r['baseline_candidate_count'] for r in selected])),
            expanded_mean_count=float(np.mean([r['candidate_count'] for r in selected])))
        sources = sorted({source for row in selected for source in row['good_candidate_sources']})
        result['proposals']['good_available_by_source'] = {
            source: sum(source in row['good_candidate_sources'] for row in selected) for source in sources}
        return result

    summary = {scope: summarize([r for r in records if scope == 'all112' or r['scope'] == scope])
               for scope in ['previous96', 'fresh16_v50', 'all112']}
    prior_root = RESEARCH/'target_v50_eval'
    for name, digest in read(prior_root/'evaluation-frozen.json')['files'].items():
        assert sha(prior_root/name) == digest
    prior = read(prior_root/'comparison.json')
    prior_rows = {r['id']: r for r in prior['rows']}
    unchanged = [r for r in records if r['metadata_orientation_unchanged']]
    changed = [r for r in records if not r['metadata_orientation_unchanged']]
    for record in unchanged:
        for method in ['v47', 'v49', 'v50']:
            assert record[method] == prior_rows[record['id']][method]
    metadata_subsets = dict(orientation1_or_absent=summarize(unchanged),
                            orientation_changes=summarize(changed) if changed else None)
    per_model = {scope: {key: summarize([r for r in records if r['scope'] == scope and r['model'] == key])
                         for key in sorted(meshes)} for scope in ['previous96', 'fresh16_v50']}
    write(HERE/'answers-used.json', used_answers)
    write(HERE/'comparison.json', dict(
        summary=summary, per_model=per_model, rows=records,
        orientation_unchanged_metrics_reproduced=True,
        metadata_defined_subsets=metadata_subsets, original_primary_summary=prior['summary'],
        experiment='posthoc_display_orientation_provider_K_sensitivity',
        posthoc_not_independent=True, provider_K_GT_display_convention_verified=False,
        physical_camera_correction_claimed=False, old_primary_overwritten=False,
        selected_v50_variant=model_freeze.parent.name,
        previous96_is_regression=True, fresh16_new_images=False, fresh16_new_products=False,
        fresh16_new_source=False, independent_capture_sessions_verified=False,
        training_or_retuning_from_answers=False, previous_answers_already_known=True,
        assembly_error_detection_measured=False,
        app_applied=False, proposal_availability_is_oracle_diagnostic=True,
        v49_v50_identical_candidate_lists=True,
        v50_top_correct_semantics='raw v50 score rank on the identical expanded candidate list; before fixed acceptance policy',
        v49_top_correct_semantics='raw context CNN rank; final selection may preserve the v47 baseline by fixed gate/margin'))
    write(HERE/'evaluation-frozen.json', dict(
        prediction_freeze_sha256=sha(HERE/'predictions-frozen.json'),
        files={name: sha(HERE/name) for name in ['comparison.json', 'answers-used.json', 'evaluate.py']},
        training_or_retuning_from_answers=False, posthoc_not_independent=True))
    preview = HERE/'previews'
    preview.mkdir(exist_ok=True)
    for scope, images in tiles.items():
        for start in range(0, len(images), 16):
            sheet = Image.new('RGB', (1536, 1024), 'white')
            for j, tile in enumerate(images[start:start+16]):
                sheet.paste(tile, ((j % 4)*384, (j//4)*256))
            sheet.save(preview/f'{scope}-{start//16+1}.png')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
