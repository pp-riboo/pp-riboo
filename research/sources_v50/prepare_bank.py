"""Freeze references to existing public training files; do not copy images."""
from pathlib import Path
import json
from generic_data import HERE, RESEARCH, DATA, LOCK, sha, data_path, validate_rows


def main():
    if LOCK.exists():
        raise FileExistsError('Training data lock already exists; do not overwrite it')
    source = RESEARCH / 'sources_v49'
    read_rows = lambda name: [json.loads(line) for line in
                             (source / name).read_text(encoding='utf-8').splitlines() if line.strip()]
    train, dev = read_rows('ycbv-train.jsonl'), read_rows('ycbv-dev.jsonl')
    validate_rows(train, dev)
    subset = json.loads((source / 'ycbv-subset.json').read_text(encoding='utf-8'))
    images = {r['image']: r for r in subset['rows'] if r['role'] == 'train'}
    files = {r['path']: r for r in subset['files']}
    if set(images) != {r['image'] for r in train}:
        raise ValueError('Subset and manifest training image lists differ')
    output_images = {}
    for name, row in images.items():
        if sha(data_path(name)) != row['image_sha256']:
            raise ValueError('Existing training RGB does not match its acquisition hash')
        output_images[name] = dict(sha256=row['image_sha256'], scene=row['scene'],
                                   role='train', generic_non_lego=True)
    masks = {}
    instances = []
    for row in train:
        expected = files[row['mask']]['sha256']
        if sha(data_path(row['mask'])) != expected:
            raise ValueError('Existing training mask does not match its acquisition hash')
        masks[row['mask']] = expected
        instances.append({key: row[key] for key in
                          ['image', 'mask', 'scene', 'frame', 'object_id', 'box_xyxy']})
    output = dict(
        source_metadata={f'sources_v49/{name}': sha(source/name) for name in
                         ['ycbv-train.jsonl', 'ycbv-dev.jsonl', 'ycbv-subset.json']},
        allowed_train_scenes=['000000', '000001', '000002'],
        held_out_generic_scene='000003', generic_dev_images_used=False,
        images=output_images, masks=masks, instances=instances,
        LEGO=False, assembly_error_labels=False, newly_downloaded_images=0,
        gpu_training_performed_by_this_loader=False, cad_files_loaded=False,
        data_root='sources_v49/ycbv_scene_subset',
        allowed_use='Training backgrounds/distractors in explicitly synthetic scenes only')
    with LOCK.open('x', encoding='utf-8') as stream:
        json.dump(output, stream, indent=2)
    print(json.dumps(dict(train_images=len(images), train_masks=len(masks),
                          dev_pixels_read=False, new_downloads=0)))


if __name__ == '__main__':
    main()
