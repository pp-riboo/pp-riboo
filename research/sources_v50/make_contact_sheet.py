"""Visual QA preview only; read existing preparation PNGs without changing them."""
from pathlib import Path
import json
from PIL import Image, ImageDraw, ImageOps
from generic_data import HERE, RESEARCH, sha


def main():
    folder = RESEARCH/'target_v50/scenes'
    manifest_path = RESEARCH/'target_v50/scenes.json'
    previous_path = HERE/'contact-sheet.json'
    previous = json.loads(previous_path.read_text(encoding='utf-8')) if previous_path.exists() else None
    same_selection = False
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if previous is not None:
            index = {r['id']: r for r in manifest}
            wanted = [index[r['scene_id']] for r in previous['rows']]
            for old_row, current in zip(previous['rows'], wanted):
                path = RESEARCH/'target_v50'/current['image']
                if path.relative_to(RESEARCH).as_posix() != old_row['image'] or sha(path) != old_row['sha256']:
                    raise ValueError('Prepared PNGs differ from the provisional preview; investigate before relabeling')
            same_selection = True
        else:
            wanted = [r for r in manifest if r['role'] == 'train' and r['kind'].startswith('synthetic_')][:12]
        rows = [dict(path=RESEARCH/'target_v50'/r['image'], scene_id=r['id'],
                     role=r['role'], kind=r['kind']) for r in wanted]
        pending = False
    else:
        rows = [dict(path=p, scene_id=p.stem, role='pending', kind='pending')
                for p in sorted(folder.glob('*.png'))[:12]]
        pending = True
    if len(rows) != 12:
        raise ValueError('Wait for twelve complete scene PNGs before visual QA')
    sheet = Image.new('RGB', (1280, 864), (245, 245, 245))
    draw = ImageDraw.Draw(sheet)
    title = ('Preparation preview: first 12 PNGs; role/kind pending final manifest' if pending else
             'Same first 12 preparation PNGs: final manifest labels' if same_selection else
             'Training synthetic scenes: first 12 in frozen scene manifest')
    draw.text((12, 10), title, fill=(20, 20, 20))
    records = []
    for i, row in enumerate(rows):
        digest = sha(row['path'])
        with Image.open(row['path']) as source:
            rgb = source.convert('RGB')
            tile = ImageOps.contain(rgb, (316, 240))
        if sha(row['path']) != digest:
            raise RuntimeError('Source PNG changed while making its QA preview')
        x, y = (i % 4)*320, 40 + (i//4)*274
        sheet.paste(tile, (x+(320-tile.width)//2, y))
        draw.text((x+6, y+244), f'{row["scene_id"]}  {row["role"]} / {row["kind"]}', fill=(20, 20, 20))
        records.append(dict(image=row['path'].relative_to(RESEARCH).as_posix(),
                            sha256=digest, scene_id=row['scene_id'], role=row['role'], kind=row['kind']))
    output = HERE/'preparation-contact-sheet.png'
    sheet.save(output)
    (HERE/'contact-sheet.json').write_text(json.dumps(dict(
        preview_only=True, role_kind_pending_final_manifest=pending, source_files_unmodified=True,
        same_images_as_provisional=same_selection,
        final_scene_manifest_sha256=sha(manifest_path) if manifest_path.exists() else None,
        newly_captured_training_images=0, rows=records, preview_sha256=sha(output)), indent=2), encoding='utf-8')
    print(json.dumps(dict(preview='research/sources_v50/preparation-contact-sheet.png',
                          count=len(records), provisional_types=pending)))


if __name__ == '__main__':
    main()
