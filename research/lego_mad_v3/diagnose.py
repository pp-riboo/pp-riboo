"""Exploratory diagnosis uses only the previously seen v2 cohort; never new test."""
import importlib.util
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from predict import FeatureEncoder, extract_views, foreground

ROOT = Path(__file__).resolve().parent

def main():
    torch.set_num_threads(2)
    spec = importlib.util.spec_from_file_location("unchanged_v2_diagnosis", ROOT.parent / "lego_mad_v2/predict.py")
    old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    baseline = old.Predictor(ROOT.parent / "lego_mad_v2/results")
    encoder = FeatureEncoder(baseline.bundle["backbone_state"])
    old_report = json.loads((ROOT.parent / "lego_mad_v2/results/evaluation.json").read_text(encoding="utf-8"))
    rows = []
    gallery = Image.new("RGB", (1200, 900), "white"); draw = ImageDraw.Draw(gallery)
    for index, category in enumerate(("Elephant", "Parrot", "Pig")):
        path = ROOT.parent / "lego_mad_v2/real/MAD-Real" / category / "train/good/0.jpg"
        with Image.open(path) as image:
            image = image.convert("RGB"); views = extract_views(encoder, image)
            display = image.resize((400, 400)); d = ImageDraw.Draw(display)
            d.rectangle(tuple(value * 400 for value in views['box']), outline="red", width=3)
            crop = image.crop(tuple(int(value * image.size[i % 2]) for i, value in enumerate(views['box'])))
        gallery.paste(display, (index * 400, 25)); gallery.paste(ImageOps.pad(crop, (400, 400)), (index * 400, 460))
        draw.text((index * 400 + 5, 5), category + " fit normal 0: automatic crop", fill="black")
        draw.text((index * 400 + 5, 435), f"foreground {views['foreground_fraction']:.3f}; fallback={views['fallback']}", fill="black")
    gallery.save(ROOT / "fit-only-foreground-diagnostic.png")
    for entry in old_report['rows']:
        path = ROOT.parent / "lego_mad_v2" / entry['image']
        category = path.parts[-4]
        with Image.open(path) as image:
            image = image.convert('RGB')
            score, heatmap, _ = baseline.raw(image, category)
            patches, global_, shape = encoder.encode(image)
            mask, _, fallback = foreground(patches, shape)
            gray = np.asarray(image.convert('L').resize((256, 256)), dtype=float)
        top = heatmap >= np.quantile(heatmap, .99)
        row = {"category": category, "image": entry['image'], "actual_label": entry['actual_label'],
            "v2_distance": score, "top_score_outside_foreground_fraction": float((top & ~mask).sum() / max(1, top.sum())),
            "foreground_fraction": float(mask.mean()), "foreground_fallback": fallback,
            "gray_edge_energy": float(np.abs(np.diff(gray, axis=0)).mean() + np.abs(np.diff(gray, axis=1)).mean())}
        if entry['actual_label'] == 'missing':
            target = path.parents[2] / 'ground_truth/Missing' / (path.stem + '.png')
            with Image.open(target) as gt: gt_mask = np.asarray(gt.convert('L').resize((32,32), Image.Resampling.NEAREST)) > 127
            row['top_score_in_error_mask_fraction'] = float((top & gt_mask).sum() / max(1, top.sum()))
            row['error_mask_fraction'] = float(gt_mask.mean())
        rows.append(row)
    summary = {}
    for category in ("Elephant", "Parrot", "Pig"):
        summary[category] = {}
        for label in ('normal', 'missing'):
            subset = [r for r in rows if r['category'] == category and r['actual_label'] == label]
            summary[category][label] = {key: float(np.mean([r[key] for r in subset])) for key in
                ['v2_distance','top_score_outside_foreground_fraction','foreground_fraction','gray_edge_energy']}
            if label == 'missing':
                summary[category][label]['mean_top_score_in_error_mask_fraction'] = float(np.mean([r['top_score_in_error_mask_fraction'] for r in subset]))
    (ROOT / 'diagnosis.json').write_text(json.dumps({'scope':'already_seen_v2_test_exploratory_only',
        'foreground_warning':'Automatic feature saliency is a heuristic, not an object ground-truth mask. Error GT is used only to audit old score locations, never by v3 inference/training.',
        'summary':summary,'rows':rows}, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))

if __name__ == '__main__': main()
