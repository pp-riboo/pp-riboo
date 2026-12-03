"""Recompute all saved LEGO evaluations; validate splits, gradients, hashes and privacy."""
import hashlib
import importlib.util
import json
import os
import zipfile
from pathlib import Path
import predict

t = predict.training
ROOT = t.ROOT
OUT = ROOT / 'results/lego'


def metrics(rows):
    tp = sum(r['label'] and r['raw_error'] for r in rows)
    fn = sum(r['label'] and not r['raw_error'] for r in rows)
    fp = sum(not r['label'] and r['raw_error'] for r in rows)
    tn = len(rows) - tp - fn - fp
    return {'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn,
            'missing_recall': tp / (tp + fn), 'normal_false_alarm_rate': fp / (fp + tn),
            'balanced_accuracy': (tp / (tp + fn) + tn / (tn + fp)) / 2,
            'macro_f1': (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fp + fn)) / 2}


def main():
    t.torch.set_num_threads(2)
    t.torch.backends.cudnn.allow_tf32 = False
    t.torch.backends.cuda.matmul.allow_tf32 = False
    records = t.read(OUT / 'records.json')
    folds = t.read(OUT / 'folds.json')
    comparison = t.read(OUT / 'comparison.json')
    prior_path = t.R / 'vision_improvement_v2/results/lego/comparison.json'
    prior = [r for r in t.read(prior_path)['rows'] if r['category'] in comparison['categories']]
    started = t.read(OUT / 'started.json')
    assert started['source_sha256'] == t.sha(ROOT / 'train_missing.py') == t.sha(OUT / 'training-source-at-start.py')
    assert started['protocol_sha256'] == t.sha(ROOT / 'protocol.json')
    assert sorted((r['path'], r['label']) for r in prior) == sorted((r['path'], r['label']) for r in comparison['rows'])
    identities = [v.lower() for k in ['USERPROFILE', 'USERNAME', 'COMPUTERNAME'] if (v := os.environ.get(k)) and len(v) > 1]
    # Check only this Codex-created experiment and its model metadata, not unrelated files.
    scanned = 0
    for p in ROOT.rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts or 'source-notes' in p.parts:
            continue
        texts = []
        if p.suffix == '.pt':
            with zipfile.ZipFile(p) as z:
                texts = [z.read(n).decode('utf-8', errors='ignore') for n in z.namelist() if n.endswith('.pkl')]
        elif p.suffix in ['.json', '.py', '.log']:
            texts = [p.read_text(encoding='utf-8-sig')]
        for text in texts:
            assert not any(v in text.lower() for v in identities), 'Local identity found'
            scanned += 1
    for r in records:
        assert t.sha(t.R / r['path']) == r['sha256']
        assert Path(r['path']).parent.name in ['good', 'Missing']
        if r['label']:
            assert r['mask_fraction'] > 0 and t.sha(t.R / r['mask']) == r['mask_sha256']
        else:
            assert r['mask'] is None and r['mask_fraction'] == 0
    by_path = {r['path']: r for r in records}
    initial = t.torch.load(t.R / 'lego_mad_v2/weights/resnet18-f37072fd.pth', weights_only=True)
    diagnostics = []
    max_score_difference = 0.
    replayed = 0
    for fold in folds:
        fit, dev, test = (set(fold[k]) for k in ['fit_paths', 'development_paths', 'evaluation_paths'])
        assert not (fit & dev or fit & test or dev & test)
        assert all(by_path[p]['role'] == 'fit' or by_path[p]['category'] not in [fold['held_out'], fold['development_category']] for p in fit)
        ck = OUT / (fold['held_out'] + '.pt')
        assert t.sha(ck) == fold['checkpoint_sha256']
        checkpoint = t.torch.load(ck, weights_only=True, map_location='cpu')
        assert fold['proof']['cuda'] and fold['proof']['encoder_gradients_observed']
        changed = sum(not t.torch.equal(v, initial[k.removeprefix('encoder.')]) for k, v in checkpoint['state'].items() if k.startswith('encoder.') and v.is_floating_point())
        assert changed == fold['proof']['changed_encoder_tensors'] > 0
        model = t.MissingNet().cuda().eval()
        model.load_state_dict(checkpoint['state'])
        rows = [r for r in comparison['rows'] if r['category'] == fold['held_out']]
        x = t.old.load_images([t.R / r['path'] for r in rows], 384, pad=False)
        scores, maps = t.infer(model, x)
        for r, score, prob in zip(rows, scores, maps):
            delta = abs(float(score) - r['score'])
            max_score_difference = max(max_score_difference, delta)
            assert delta < 1e-5
            assert bool(score > checkpoint['threshold']) == r['raw_error']
            assert abs(float((prob > .5).float().mean()) - r['predicted_mask_fraction']) < 1e-7
            if r['label']:
                with t.Image.open(t.R / r['mask']) as im:
                    gt = t.torch.from_numpy(t.np.array(im.convert('L').resize((96, 96), t.Image.Resampling.NEAREST)) > 127)[None]
                pred = prob > .5
                iou = float((pred & gt).sum() / (pred | gt).sum().clamp_min(1))
                assert abs(iou - r['mask_iou_at_half']) < 1e-7
            replayed += 1
        # Exercise the public entry point on both labels in every category.
        for label in [0, 1]:
            r = next(r for r in rows if r['label'] == label)
            response = predict.predict('lego', t.R / r['path'], fold['held_out'])
            assert response['source'] == 'model' and response['status'] == 'uncertain' and not response['can_advance']
            assert not response['localization_available'] and abs(response['score'] - r['score']) < 1e-5
        diagnostics.append({'category': fold['held_out'], 'encoder_tensors_changed': changed,
                            'selected_epoch': fold['selected_epoch'], 'max_mask_probability': float(maps.max()),
                            'first_train_loss': fold['history'][0]['train_loss'], 'last_train_loss': fold['history'][-1]['train_loss'],
                            'first_development_f1': fold['history'][0]['development_macro_f1'],
                            'last_development_f1': fold['history'][-1]['development_macro_f1']})
        del model
    origami = predict.predict('origami')
    assert origami['source'] == 'unavailable' and origami['score'] is None and not origami['can_advance']
    result = {'all_checks_passed': True, 'saved_checkpoint_images_replayed': replayed,
              'max_score_difference': max_score_difference, 'cli_entry_cases': 13,
              'training_source_and_protocol_unchanged': True, 'fit_dev_test_disjoint_per_fold': True,
              'note': 'Held category fit/calibration normals are permitted support. Exact image checks do not prove independent physical assemblies.',
              'previous_comparison_sha256': t.sha(prior_path), 'previous': metrics(prior), 'current': metrics(comparison['rows']),
              'diagnostics': diagnostics, 'mask_fraction_median': float(t.np.median([r['mask_fraction'] for r in records if r['label']])),
              'known_local_identity_matches': 0, 'scanned_local_text_or_metadata_items': scanned,
              'origami_error_training_completed': False, 'can_advance': False}
    t.dump(ROOT / 'verification.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'diagnostics'}, indent=2))


if __name__ == '__main__':
    main()
