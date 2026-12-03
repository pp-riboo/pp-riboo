"""Real-image candidate evidence and scene-relative ranking for a supplied CAD."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT.parent
sys.path.insert(0, str(RESEARCH / "target_v50_calibrated"))
import runtime50
from common_calibrated50 import (
    cv2, np, torch, F, Image, context_crop, tensor, geom, pair_features,
    query_parent, QualityHead, read, sha, runtime49, reference_bank,
)


def silhouette(mask):
    """Aspect-preserving mask in the same square support as a v49 reference crop."""
    y, x = np.where(mask)
    if not len(x):
        return np.zeros(256, np.float32)
    cutout = mask[y.min():y.max()+1, x.min():x.max()+1].astype(np.uint8)
    height, width = cutout.shape
    side = max(2, round(max(height, width) * 1.2))
    square = np.zeros((side, side), np.uint8)
    top, left = (side-height)//2, (side-width)//2
    square[top:top+height, left:left+width] = cutout
    return cv2.resize(square.astype(np.float32), (16, 16), interpolation=cv2.INTER_AREA).flatten()


def render_shapes(paths):
    shapes = []
    for path in paths:
        with Image.open(path) as frame:
            mask = np.array(frame.convert("RGB")).min(2) < 225
        grid = silhouette(mask).reshape(16, 16)
        shapes.extend(np.rot90(grid, k).copy().flatten() for k in range(4))
    return torch.from_numpy(np.stack(shapes)).cuda()


class EvidenceHead(torch.nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.register_buffer("center", torch.zeros(dimension))
        self.register_buffer("scale", torch.ones(dimension))
        self.network = torch.nn.Sequential(
            torch.nn.Linear(dimension, 48), torch.nn.LayerNorm(48), torch.nn.SiLU(),
            torch.nn.Dropout(0.12), torch.nn.Linear(48, 16), torch.nn.SiLU(),
            torch.nn.Linear(16, 1),
        )

    def forward(self, evidence):
        return self.network(((evidence-self.center)/self.scale).clamp(-6, 6)).squeeze(-1)


def scene_contrasts(values):
    """Two bounded relative features per channel; no ordering of tied candidates."""
    median = values.median(0).values
    return torch.cat((values - median, values - values.max(0).values), 1)


class ProposalMatcher51:
    def __init__(self, preparing=False):
        parent = RESEARCH/"target_v50_calibrated"
        verified = read(parent/"frozen.json")
        assert sha(parent/"model.pt") == verified["model_sha256"]
        self.reference = query_parent().eval().requires_grad_(False)
        self.query = query_parent()
        checkpoint = torch.load(parent/"model.pt", weights_only=True, map_location="cpu")
        self.query.load_state_dict(checkpoint["state"])
        self.query.eval().requires_grad_(False)
        self.old_head = QualityHead().cuda().eval().requires_grad_(False)
        self.old_head.load_state_dict(checkpoint["head"])
        self.banks = {}
        if preparing:
            return
        lock = read(ROOT/"frozen.json")
        for name, expected in lock["files"].items():
            assert sha(ROOT/name) == expected, name
        assert lock["v50_parent_freeze"] == sha(parent/"frozen.json")
        model = torch.load(ROOT/"model.pt", weights_only=True, map_location="cpu")
        self.head = EvidenceHead(model["dimension"]).cuda().eval().requires_grad_(False)
        self.head.load_state_dict(model["state"])
        self.null = torch.load(ROOT/"null.pt", weights_only=True, map_location="cuda")
        self.gate = lock["policy"]["gate"]

    def bank(self, key, paths):
        if key not in self.banks:
            self.banks[key] = reference_bank(self.reference, paths)
            self.banks[key]["shape"] = render_shapes(paths)

    @torch.inference_mode()
    def describe(self, native, proposals, prob):
        if not proposals:
            return None
        h, w = native.shape[:2]
        scaled = np.array([w, h, w, h]) / 256
        contexts, masked, shape = [], [], []
        for p in proposals:
            mask = cv2.resize(p["mask"].astype(np.uint8), (w,h), interpolation=cv2.INTER_NEAREST)>0
            contexts.append(tensor(context_crop(native, np.asarray(p["box"])*scaled)))
            masked.append(tensor(runtime49.old.crop(native,mask)[0]))
            shape.append(silhouette(mask))
        def encode(model, images):
            outputs = [model.encode(x.cuda().float(),"query",True) for x in torch.stack(images).split(32)]
            return tuple(torch.cat([x[index] for x in outputs]) for index in (0, 1))
        return (*encode(self.query, contexts), *encode(self.reference, masked),
                torch.from_numpy(np.stack(shape)).cuda(), geom(proposals,prob).cuda())

    @torch.inference_mode()
    def evidence(self, descriptor, key):
        z, token, mz, mt, shape, geometry = descriptor
        bank = self.banks[key]
        parent_features = pair_features(z, token, bank, geometry)
        parent_logit = self.old_head(parent_features)
        parent_scores = parent_logit.sigmoid()
        masked_similarity = mz @ bank["z"].T
        context_similarity = z @ bank["z"].T
        shapes = bank["shape"]
        shared = shape @ shapes.T
        overlap = shared / (shape.sum(1,keepdim=True)+shapes.sum(1)[None]-shared).clamp_min(1e-4)
        score, best = masked_similarity.max(1)
        row = torch.arange(len(z), device=z.device)
        local = mt @ bank["tokens"][best].transpose(1,2)
        cq = local.max(2).values
        cr = local.max(1).values
        # A gallery reserved from training objects only; ignore exact target
        # identities, including any alias with the same complete rendered bank.
        def identity(name):
            return tuple(sorted(name.rsplit("/", 1)[-1].split("_")))
        distractors = [v for name,v in self.null.items() if identity(name) != identity(key)
                       and not torch.allclose(v,bank["z"][::12],atol=1e-5,rtol=1e-5)]
        contrast = (mz @ torch.cat(distractors).T).max(1).values
        core = torch.stack([parent_logit, score, masked_similarity.topk(3,1).values.mean(1),
                            context_similarity.max(1).values, score-contrast,
                            score-masked_similarity.median(1).values, overlap.max(1).values,
                            overlap[row,best], masked_similarity[row,overlap.argmax(1)],
                            (masked_similarity + overlap).max(1).values,
                            cq.mean(1), cr.mean(1), cq.min(1).values, cr.min(1).values,
                            local.diagonal(dim1=1,dim2=2).mean(1)],1)
        # Exclude absolute screen position. Keep fill and foreground support as corroboration.
        evidence = torch.cat([core, scene_contrasts(core), geometry[:,[2,4,5]]],1)
        assert torch.isfinite(evidence).all()
        return evidence, parent_scores

    @torch.inference_mode()
    def analyze_proposals(self, native, proposals, prob, key):
        if not proposals:
            return dict(scores=[], index=None, v50_scores=[])
        features, previous = self.evidence(self.describe(native,proposals,prob),key)
        scores = self.head(features).sigmoid().cpu().tolist()
        index = int(np.argmax(scores))
        return dict(scores=scores,index=index if scores[index]>=self.gate else None,
                    v50_scores=previous.cpu().tolist())
