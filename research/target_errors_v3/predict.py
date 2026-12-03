"""Offline research inference; never approves a guide step or invents a fold result."""
import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('missing_training', ROOT / 'train_missing.py')
training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)
torch = training.torch


def predict(task, image=None, category=None):
    if task == 'origami':
        return {'task': 'real_wrong_fold', 'source': 'unavailable',
                'status': 'unavailable', 'score': None, 'can_advance': False,
                'reason': 'No verified real wrong-fold training labels or trained error model.'}
    folds = training.read(ROOT / 'results/lego/folds.json')
    fold = next((f for f in folds if f['held_out'] == category), None)
    if fold is None or image is None:
        raise ValueError('LEGO requires an image and one of the six recorded research categories')
    path = ROOT / 'results/lego' / (category + '.pt')
    if training.sha(path) != fold['checkpoint_sha256']:
        raise ValueError('Checkpoint hash mismatch')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = training.MissingNet().to(device).eval()
    model.load_state_dict(checkpoint['state'])
    with training.Image.open(image) as im:
        rgb = training.ImageOps.exif_transpose(im).convert('RGB')
        rgb = rgb.resize((384, 384), training.Image.Resampling.BILINEAR)
        x = torch.from_numpy(training.np.array(rgb, copy=True)).permute(2, 0, 1)[None]
    with torch.inference_mode():
        logits, _ = model(training.old.normalize(x.to(device).float()))
        prob = logits.sigmoid().flatten()
        score = float(prob.topk(max(1, prob.numel() // 100)).values.mean())
    return {'task': 'real_LEGO_missing_part', 'source': 'model', 'status': 'uncertain',
            'category': category, 'score': score, 'threshold': checkpoint['threshold'],
            'raw_missing_prediction': score > checkpoint['threshold'],
            'can_advance': False, 'localization_available': False,
            'reason': 'Research OOF model; low recall, false alarms and failed localization. No step-specific approval.'}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--task', choices=['lego', 'origami'], required=True)
    p.add_argument('--image', type=Path)
    p.add_argument('--category')
    a = p.parse_args()
    print(json.dumps(predict(a.task, a.image, a.category), ensure_ascii=False, indent=2))
