"""Target-conditioned, scene-level candidate choice using frozen v47 features.

Local tokens are visual cells, not labelled LEGO part instances. No error/pose
approval is implemented here. All candidates and an explicit none outcome are
compared together; no candidate depends on its input order or screen position.
"""
from pathlib import Path
import sys

V48 = Path(__file__).resolve().parent
RESEARCH = V48.parent
sys.path.insert(0, str(RESEARCH / 'vision_v46_eval'))
import runtime46 as old
from runtime46 import torch, np, cv2, Image, read, write, sha, setup, tensor

F = torch.nn.functional
FEATURE_DIM = 238


class ChoiceNet(torch.nn.Module):
    def __init__(self, dimension=FEATURE_DIM):
        super().__init__()
        self.register_buffer('mean', torch.zeros(dimension))
        self.register_buffer('std', torch.ones(dimension))
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(dimension, 64), torch.nn.SiLU(),
            torch.nn.Dropout(.1), torch.nn.Linear(64, 32), torch.nn.SiLU(),
            torch.nn.Linear(32, 3))

    def forward(self, features):
        result = self.layers(((features - self.mean) / self.std).clamp(-8, 8))
        # Coverage/purity are separately supervised continuous mask quantities.
        score = result[..., 0] + .5 * F.logsigmoid(result[..., 1:]).sum(-1)
        return score, result[..., 1:]


def scene_probabilities(logits, valid):
    """Null class is always available, including when there are no proposals."""
    z = logits.masked_fill(~valid, -1e4)
    return torch.cat([z, z.new_zeros((*z.shape[:-1], 1))], -1).softmax(-1)


class TargetRegions48:
    def __init__(self, load_head=True):
        prior = old.CorrectedMatching()
        self.regions = prior.regions
        self.cnn = prior.encoders['finetuned']
        parent = RESEARCH / 'parts_v47_train'
        frozen = read(parent / 'frozen.json')
        assert sha(parent / 'model.pt') == frozen['model_sha256']
        self.cnn.load_state_dict(torch.load(parent / 'model.pt', weights_only=True,
                                           map_location='cpu')['state'])
        self.cnn.eval().requires_grad_(False)
        self.banks = {}
        self.models = []
        if load_head:
            lock = read(V48 / 'frozen.json')
            assert sha(parent / 'model.pt') == lock['v47_model_sha256']
            assert sha(Path(__file__)) == lock['sources']['runtime48.py']
            self.policy = lock['policy']
            for row in lock['models']:
                path = V48 / row['path']
                assert sha(path) == row['sha256']
                checkpoint = torch.load(path, weights_only=True, map_location='cpu')
                model = ChoiceNet(checkpoint['dimension']).cuda().eval()
                model.load_state_dict(checkpoint['state'])
                self.models.append(model)

    @torch.inference_mode()
    def describe(self, images, masks, reference=False):
        result = {key: [] for key in ['global', 'raw', 'tokens', 'mask', 'weight']}
        for start in range(0, len(images), 32):
            x = old.norm(images[start:start+32].cuda().float())
            mask = masks[start:start+32].cuda().float()
            e = self.cnn.backbone.encoder
            x = e.maxpool(e.relu(e.bn1(e.conv1(x))))
            x = e.layer4(e.layer3(e.layer2(e.layer1(x))))
            spatial = self.cnn.backbone.spatial(x)
            raw = F.normalize(self.cnn.backbone.projector(torch.cat([
                x.mean((2, 3)), F.adaptive_avg_pool2d(spatial, (3, 3)).flatten(1)], 1)), dim=1)
            result['raw'].append(raw)
            result['global'].append(self.cnn.metric.reference(raw) if reference
                                    else self.cnn.metric.query(raw))
            result['tokens'].append(F.normalize(F.adaptive_avg_pool2d(spatial, (4, 4))
                                                .flatten(2).transpose(1, 2), dim=2))
            result['mask'].append(F.adaptive_avg_pool2d(mask[:, None], (8, 8)).flatten(1))
            result['weight'].append(F.adaptive_avg_pool2d(mask[:, None], (4, 4)).flatten(1))
        return {key: torch.cat(values) for key, values in result.items()}

    @torch.inference_mode()
    def bank(self, key, paths):
        if key not in self.banks:
            images, masks = [], []
            for path in paths:
                rgb = np.array(Image.open(path).convert('RGB'))
                cropped, mask = old.crop(rgb, rgb.min(2) < 225)
                for k in range(4):
                    images.append(torch.rot90(tensor(cropped), k, (1, 2)))
                    masks.append(torch.rot90(torch.from_numpy(mask.copy()), k, (0, 1)))
            self.banks[key] = self.describe(torch.stack(images), torch.stack(masks), True)
        return self.banks[key]

    @torch.inference_mode()
    def features(self, native, proposals, key):
        if not proposals:
            return torch.empty((0, FEATURE_DIM), device='cuda'), torch.empty(0, device='cuda')
        h, w = native.shape[:2]
        pairs = [old.crop(native, cv2.resize(p['mask'].astype('uint8'), (w, h),
                                             interpolation=cv2.INTER_NEAREST) > 0)
                 for p in proposals]
        descriptors = self.describe(torch.stack([tensor(a) for a, m in pairs]),
                                    torch.stack([torch.from_numpy(m.copy()) for a, m in pairs]))
        details = []
        baseline = []
        for i in range(len(proposals)):
            query = {key: value[i] for key, value in descriptors.items()}
            evidence = old.pair_features(query, self.banks[key])
            order = evidence[:, 0].argsort(descending=True)[:16]
            chosen = evidence[order]
            baseline.append(chosen[:3, 0].mean())
            details.append(torch.cat([chosen[:3].mean(0), chosen.mean(0),
                                      chosen[:, :16].std(0, unbiased=False),
                                      chosen[:, :16].amax(0)]))
        baseline = torch.stack(baseline)
        output = []
        for i, proposal in enumerate(proposals):
            other = torch.cat([baseline[:i], baseline[i+1:]])
            has_other = float(len(other) > 0)
            competitor = other.max() if len(other) else baseline.new_tensor(0.)
            native_mask = cv2.resize(proposal['mask'].astype('uint8'), (w, h),
                                     interpolation=cv2.INTER_NEAREST) > 0
            yy, xx = np.where(native_mask)
            width, height = max(1, int(xx.max()-xx.min()+1)), max(1, int(yy.max()-yy.min()+1))
            mask_fraction = float(native_mask.mean())
            # No sequence IDs, ground truth, or absolute x/y coordinates enter the head.
            scene = torch.stack([
                baseline[i], competitor, (baseline[i]-competitor)*has_other,
                baseline.mean(), baseline.std(unbiased=False), baseline.softmax(0)[i],
                baseline.new_tensor(np.log1p(len(proposals))), baseline.new_tensor(has_other),
                baseline.new_tensor(proposal['mean_probability']),
                baseline.new_tensor(mask_fraction), baseline.new_tensor(width*height/(w*h)),
                baseline.new_tensor(float(native_mask.sum())/(width*height)),
                baseline.new_tensor(np.log(width/height)),
                baseline.new_tensor(float(descriptors['weight'][i].mean()))])
            output.append(torch.cat([details[i], scene]))
        x = torch.stack(output).float()
        assert x.shape[1] == FEATURE_DIM and torch.isfinite(x).all()
        return x, baseline

    @torch.inference_mode()
    def decide(self, features):
        if len(features) == 0:
            return dict(index=None, probabilities=[], none_probability=1.)
        outputs = []
        for model in self.models:
            score, _ = model(features)
            outputs.append(torch.cat([score, score.new_zeros(1)]).softmax(0))
        probability = torch.stack(outputs).mean(0)
        i = int(probability[:-1].argmax())
        accepted = (float(probability[i]) >= self.policy['gate']
                    and probability[i] > probability[-1])
        return dict(index=i if accepted else None, probabilities=probability[:-1].cpu().tolist(),
                    none_probability=float(probability[-1]))
