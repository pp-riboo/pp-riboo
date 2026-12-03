"""Research-only MobileNetV3 transfer learning. Never an assembly approval model.

Target: normalized progress within a *normal* origami demonstration.
Split unit: entire sequence (not frames); held-out works never enter fitting.
All downloads/caches/results remain below this script's project directory.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=120)
    parser.add_argument('--seed', type=int, default=20261127)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.hub.set_dir(str(ROOT / 'torch-cache'))
    out = ROOT / 'results' / 'progress-baseline'
    out.mkdir(parents=True, exist_ok=True)
    metadata_path = ROOT / 'purelandfold' / 'metadata.json'
    records = json.loads(metadata_path.read_text(encoding='utf-8'))
    sequences = sorted({r['sequence'] for r in records})
    random.Random(args.seed).shuffle(sequences)
    # 27 independent sequences: 19 / 4 / 4 ~= 70 / 15 / 15 percent.
    ntrain = round(len(sequences) * .70)
    nval = round(len(sequences) * .15)
    groups = {'train': sequences[:ntrain], 'val': sequences[ntrain:ntrain+nval],
              'test': sequences[ntrain+nval:]}
    assert all(groups.values()), 'Need at least three independent groups'
    max_steps = {s: max(r['step'] for r in records if r['sequence'] == s) for s in sequences}
    assignments = {s: split for split, members in groups.items() for s in members}
    normalized = []
    hashes = {}
    for r in records:
        path = ROOT / 'purelandfold' / 'extracted' / r['sequence'] / f"{r['step']:02d}.jpg"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        split = assignments[r['sequence']]
        if digest in hashes and hashes[digest] != split:
            raise ValueError('Exact image duplicate across splits; deduplicate before training')
        hashes[digest] = split
        normalized.append({'sequence': r['sequence'], 'step': r['step'],
                           'progress': (r['step'] - 1) / (max_steps[r['sequence']] - 1),
                           'split': split, 'path': str(path.relative_to(ROOT)), 'sha256': digest})
    (out / 'split.json').write_text(json.dumps({'seed': args.seed, 'groups': groups,
                                               'records': normalized}, indent=2), encoding='utf-8')
    started = time.monotonic()
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    backbone = models.mobilenet_v3_small(weights=weights)
    backbone.classifier = nn.Identity()
    backbone.eval()
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    # Keep the complete paper/photo in view rather than center-cropping wide frames.
    preprocess = transforms.Compose([
        transforms.Lambda(lambda im: ImageOps.pad(im.convert('RGB'), (224, 224), color=(0, 0, 0))),
        transforms.ToTensor(),
        transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
    ])
    features = []
    with torch.inference_mode():
        for first in range(0, len(normalized), 24):
            batch = []
            for r in normalized[first:first+24]:
                with Image.open(ROOT / r['path']) as image:
                    batch.append(preprocess(image))
            features.append(backbone(torch.stack(batch)))
            print(f'features {min(first+24,len(normalized))}/{len(normalized)}', flush=True)
    x = torch.cat(features).clone()
    y = torch.tensor([[r['progress']] for r in normalized], dtype=torch.float32)
    ix = {s: torch.tensor([i for i,r in enumerate(normalized) if r['split'] == s]) for s in groups}
    # Only training statistics are fit. Validation selects the epoch, test is used once.
    mean = x[ix['train']].mean(0, keepdim=True)
    std = x[ix['train']].std(0, keepdim=True).clamp_min(.05)
    x = (x-mean)/std
    head = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Dropout(.15),
                         nn.Linear(64, 1), nn.Sigmoid())
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.04)
    best_mae = float('inf')
    best_state = None
    history = []
    for epoch in range(1, args.epochs+1):
        head.train()
        order = ix['train'][torch.randperm(len(ix['train']))]
        for batch in order.split(32):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(head(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
        head.eval()
        with torch.inference_mode():
            val_mae = (head(x[ix['val']])-y[ix['val']]).abs().mean().item()
            train_mae = (head(x[ix['train']])-y[ix['train']]).abs().mean().item()
        history.append({'epoch': epoch, 'train_mae': train_mae, 'val_mae': val_mae})
        if val_mae < best_mae:
            best_mae = val_mae
            best_state = copy.deepcopy(head.state_dict())
            best_epoch = epoch
        if epoch == 1 or epoch % 20 == 0:
            print(f'epoch={epoch} train_mae={train_mae:.4f} val_mae={val_mae:.4f}', flush=True)
    head.load_state_dict(best_state)
    head.eval()
    with torch.inference_mode():
        predictions = head(x).flatten()
    train_constant = y[ix['train']].mean().item()
    metrics = {}
    for split in groups:
        truth = y[ix[split]].flatten()
        pred = predictions[ix[split]]
        metrics[split] = {'count': len(ix[split]), 'sequence_count': len(groups[split]),
                          'mae': (pred-truth).abs().mean().item(),
                          'rmse': ((pred-truth).square().mean().sqrt()).item(),
                          'constant_baseline_mae': (truth-train_constant).abs().mean().item()}
    test_by_sequence = {}
    for sequence in groups['test']:
        indexes = torch.tensor([i for i,r in enumerate(normalized) if r['sequence'] == sequence])
        test_by_sequence[sequence] = (predictions[indexes]-y[indexes].flatten()).abs().mean().item()
    result = {'task': 'relative_progress_regression_normal_origami_only',
              'release_status': 'research_only_not_for_approval', 'dataset': 'PurelandFold',
              'source_license': 'CC-BY-4.0', 'architecture': 'mobilenet_v3_small_frozen+64_hidden_regression',
              'pretrained_weights': 'IMAGENET1K_V1', 'seed': args.seed, 'epochs': args.epochs,
              'selected_epoch': best_epoch, 'metrics': metrics,
              'test_by_sequence_mae': test_by_sequence,
              'elapsed_seconds': time.monotonic()-started, 'versions': {'torch':str(torch.__version__)},
              'limitations': ['No error examples or error-region labels.',
                             'Relative progress is not a per-work stage ID or correctness score.',
                             '27 single demonstrations; no device/domain robustness evidence.',
                             'Model must not be connected to production approval API.']}
    (out/'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    (out/'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
    (out/'test-predictions.json').write_text(json.dumps([
        {**normalized[i], 'prediction':predictions[i].item()} for i in ix['test'].tolist()
    ], indent=2), encoding='utf-8')
    torch.save({'backbone':backbone.state_dict(), 'head':best_state, 'feature_mean':mean,
                'feature_std':std, 'metadata':result}, out/'research-progress-mobilenetv3.pt')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
