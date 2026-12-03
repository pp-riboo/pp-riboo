"""Native-aspect v47 candidate evidence, train/dev only; never read PIXIE."""
from runtime48 import *
from scenes48 import make_scene, background_crop
from collections import Counter
import hashlib
import time


def native_pair(row):
    image_path = (RESEARCH / row['path']).resolve()
    mask_path = (RESEARCH / row['mask']).resolve()
    assert image_path.is_relative_to(RESEARCH) and mask_path.is_relative_to(RESEARCH)
    assert 'pixie' not in image_path.as_posix().lower()
    rgb = np.array(Image.open(image_path).convert('RGB'))
    mask = np.array(Image.open(mask_path).convert('L')) > 0
    assert rgb.shape[:2] == mask.shape
    h, w = mask.shape
    size = (round(w * 640 / max(w, h)), round(h * 640 / max(w, h)))
    return cv2.resize(rgb, size), cv2.resize(mask.astype('uint8'), size,
                                           interpolation=cv2.INTER_NEAREST) > 0


def main():
    setup(4801)
    assert not (V48 / 'data.pt').exists()
    started = time.monotonic()
    source = read(RESEARCH / 'alignment_v24/source/real-records.json')
    assert len(source) == 3909
    train_sequences = sorted({r['sequence'] for r in source if r['split'] == 'train'})
    dev_sequences = sorted({r['sequence'] for r in source if r['split'] == 'dev'},
                           key=lambda s: hashlib.sha256(('v48-development:' + s).encode()).hexdigest())
    assert len(train_sequences) == 100 and len(dev_sequences) == 20
    roles = {s: 'train' for s in train_sequences}
    roles.update({s: 'selection' if i < 10 else 'calibration' for i, s in enumerate(dev_sequences)})
    assert len(roles) == 120
    groups = {role: [i for i, r in enumerate(source) if roles[r['sequence']] == role]
              for role in ['train', 'selection', 'calibration']}
    # Freeze recipe and development partitions before extracting or scoring any data.
    protocol = dict(
        version=48, seed=4801, model_seeds=[4802, 4803, 4804], epochs=60,
        source='existing public MobileBrick real RGB/masks and canonical CAD; no new error labels',
        train_objects=100, selection_objects=10, calibration_objects=10,
        development_roles=roles, native_aspect=True, foreground_frozen=True,
        cnn_frozen='final v47', no_ground_truth_proposals=True,
        training='all actual detector proposals grouped by scene; listwise target-or-none loss +0.25 coverage/purity BCE; no pos_weight',
        new_synthetic='unmirrored native-aspect donor objects and procedural marker patterns, without occluding original target; same-partition sources',
        selection='lowest listwise loss on 10 selection objects per seed',
        calibration='10 disjoint development objects; retain >=95% parent correct and real IoU>=parent-.03; wrong/absent <=parent; maximize correct-2*wrong, then correct',
        gate_grid=[i / 50 for i in range(51)],
        test_in_training=False, app_applied=False, user_photos_used=False,
        source_manifest_sha256=sha(RESEARCH / 'alignment_v24/source/real-records.json'),
        parent_sha256=sha(RESEARCH / 'parts_v47_train/model.pt'))
    write(V48 / 'protocol.json', protocol)
    write(V48 / 'preserve.json', read(RESEARCH / 'parts_v47_train/preserve.json'))
    m = TargetRegions48(load_head=False)
    templates = read(RESEARCH / 'alignment_v20/source/templates-development.json')['records']
    for i, sequence in enumerate(sorted(roles)):
        paths = [(RESEARCH / 'alignment_v20' / t['path']).resolve()
                 for t in templates[sequence]['templates'] if t['roll_quarter_turns'] == 0]
        m.bank(sequence, paths)
        if (i + 1) % 30 == 0:
            print('v48 frozen v47 reference banks', i + 1, flush=True)
    features, quality, mask_quality, cosines, rows = [], [], [], [], []
    rng = np.random.default_rng(4801)
    preview = V48 / 'previews'
    preview.mkdir(exist_ok=True)

    def consume(rgb, mask, target, role, kind, source_index, wrong=None, metadata=None):
        small = cv2.resize(rgb, (256, 256))
        probability = m.regions.probabilities(tensor(small)[None])[0]
        proposals = m.regions.proposals(small, probability, .5)
        gold = cv2.resize(mask.astype('uint8'), (256, 256), interpolation=cv2.INTER_NEAREST) > 0
        truth_box = old.box_from_mask(gold, pad=0)

        def save(key, present, request_kind):
            x, baseline = m.features(rgb, proposals, key)
            start = len(features)
            if len(x):
                features.extend(x.cpu().half().unbind(0))
                cosines.extend(baseline.cpu().tolist())
            target_mask = gold if present else np.zeros_like(gold)
            for proposal in proposals:
                intersection = (proposal['mask'] & target_mask).sum()
                quality.append(old.overlap(proposal['box'], truth_box if present else None))
                mask_quality.append([float(intersection / max(1, target_mask.sum())),
                                     float(intersection / max(1, proposal['mask'].sum()))])
            rows.append(dict(role=role, kind=request_kind, target=key,
                             source_sequence=source[source_index]['sequence'], source_index=source_index,
                             present=present, start=start, end=len(features),
                             metadata=metadata or {}, synthetic=kind == 'synthetic_clutter'))
        save(target, bool(gold.any()), kind)
        if wrong is not None:
            save(wrong, False, 'wrong_cad_request')

    for role, ids in groups.items():
        sequences = sorted(s for s, r in roles.items() if r == role)
        for position, index in enumerate(ids):
            record = source[index]
            rgb, mask = native_pair(record)
            options = [s for s in sequences if s != record['sequence']]
            # Random wrong CADs, not similarity-mined near-identical assemblies.
            wrong = str(rng.choice(options)) if position % 3 == 0 else None
            consume(rgb, mask, record['sequence'], role, 'real', index, wrong)
            if position % 3 == 0:
                empty = background_crop(rgb, mask, rng)
                if empty is not None:
                    background, metadata = empty
                    consume(background, np.zeros(background.shape[:2], bool), record['sequence'],
                            role, 'real_background_crop', index, metadata=metadata)
            if position % (5 if role == 'train' else 2) == 0:
                eligible = [j for j in ids if source[j]['sequence'] != record['sequence']]
                donor_index = int(rng.choice(eligible))
                donor, donor_mask = native_pair(source[donor_index])
                composed, composed_mask, metadata = make_scene(rgb, mask, donor, donor_mask, rng)
                metadata.update(donor_index=donor_index, donor_sequence=source[donor_index]['sequence'])
                consume(composed, composed_mask, record['sequence'], role, 'synthetic_clutter',
                        index, metadata=metadata)
                if position < 20:
                    Image.fromarray(composed).save(preview / f'{role}-{position:04d}-synthetic.png')
            if (position + 1) % 400 == 0:
                print('v48 features', role, position + 1, '/', len(ids), 'requests', len(rows), flush=True)
    cache = dict(features=torch.stack(features), quality=torch.tensor(quality),
                 mask_quality=torch.tensor(mask_quality), cosines=torch.tensor(cosines))
    torch.save(cache, V48 / 'data.pt')
    manifest = dict(rows=rows, feature_shape=list(cache['features'].shape),
                    request_counts=dict(Counter(r['role'] + '/' + r['kind'] for r in rows)),
                    multi_candidate_counts=dict(Counter(r['role'] + '/' + r['kind']
                                                       for r in rows if r['end']-r['start'] > 1)),
                    source_sha256=protocol['source_manifest_sha256'],
                    cache_sha256=sha(V48 / 'data.pt'),
                    sources={p: sha(V48/p) for p in ['runtime48.py', 'prepare.py', 'scenes48.py']},
                    elapsed_seconds=time.monotonic()-started,
                    actual_error_labels=0, test_images_read=False, app_applied=False)
    write(V48 / 'manifest.json', manifest)
    print('V48 FEATURES READY', cache['features'].shape, manifest['request_counts'], flush=True)


if __name__ == '__main__':
    main()
