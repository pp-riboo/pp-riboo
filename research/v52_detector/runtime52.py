"""CAD-conditioned region retrieval with an additive learned center/size detector."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT.parent
sys.path.insert(0, str(RESEARCH / "real_v51"))
from runtime51 import ProposalMatcher51, np, torch, F, cv2, tensor, read, sha
from common50 import prior, shared, setup, write

SIDE = 256
CAP = 32


class DenseHead(torch.nn.Module):
    """CenterNet-style object centers and offsets; the feature extractor stays frozen."""

    def __init__(self):
        super().__init__()
        self.lateral = torch.nn.Conv2d(128, 48, 1)
        self.coarse = torch.nn.Conv2d(256, 48, 1)
        self.fusion = torch.nn.Sequential(torch.nn.Conv2d(96, 64, 3, padding=1),
                                          torch.nn.GroupNorm(8, 64), torch.nn.SiLU(),
                                          torch.nn.Conv2d(64, 5, 1))
        self.fusion[-1].bias.data[0] = -3.

    def forward(self, fine, coarse):
        up = F.interpolate(self.coarse(coarse.float()), size=fine.shape[-2:], mode="bilinear", align_corners=False)
        return self.fusion(torch.cat((self.lateral(fine.float()), up), dim=1))


@torch.no_grad()
def pyramid(query, batch):
    enc = query.backbone.encoder
    x = prior.norm(batch.float())
    x = enc.maxpool(enc.relu(enc.bn1(enc.conv1(x))))
    fine = enc.layer2(enc.layer1(x))
    return fine, enc.layer3(fine)


def dense_candidates(raw, original, prob):
    size = raw.shape[-1]
    heat = raw[0].sigmoid()
    peaks = heat == F.max_pool2d(heat[None,None], 3, 1, 1)[0,0]
    peak_ids = peaks.flatten().nonzero(as_tuple=True)[0]
    order = heat.flatten()[peak_ids].argsort(descending=True, stable=True)[:64]
    ids = peak_ids[order].cpu().tolist()
    raw = raw.detach().cpu().numpy()
    heat = heat.detach().cpu().numpy()
    result = list(original)
    for idx in ids:
        y, x = divmod(idx, size)
        offset = 1 / (1 + np.exp(-np.clip(raw[1:3,y,x], -12, 12)))
        center = (np.array([x,y]) + offset) * SIDE / size
        width = np.exp(np.clip(raw[3:,y,x], -2, 4)) * SIDE / size
        box = np.clip(np.r_[center-width/2, center+width/2], 0, SIDE)
        if min(box[2:]-box[:2]) < 4 or any(shared.box_iou(box,p["box"]) > .86 for p in result):
            continue
        x1,y1 = np.floor(box[:2]).astype(int)
        x2,y2 = np.ceil(box[2:]).astype(int)
        mask = np.zeros((SIDE,SIDE), bool)
        local = prob[y1:y2,x1:x2] >= .35
        mask[y1:y2,x1:x2] = local if local.mean() >= .15 else True
        result.append(dict(box=box.tolist(), mask=mask, source="learned_center_size",
                           proposal_score=float(heat[y,x]), precise_cad_mask=False))
        if len(result) >= len(original) + CAP:
            break
    return result


def center_support(raw, proposals):
    """Sample the learned center heatmap and compare predicted box size to each candidate."""
    values = raw.detach().float().cpu().numpy()
    size = values.shape[-1]
    result = []
    for p in proposals:
        box = np.asarray(p["box"])
        center = (box[:2] + box[2:]) * .5 * size / SIDE
        x,y = np.clip(center.astype(int), 0, size-1)
        nearby = values[0,max(0,y-1):y+2,max(0,x-1):x+2]
        ref = np.log(np.maximum(box[2:]-box[:2],1) * size/SIDE)
        error = np.abs(values[3:,y,x]-ref)
        result.append([values[0,y,x], nearby.max(), -error.mean(), -error.max()])
    return torch.tensor(np.array(result), dtype=torch.float32, device="cuda")


class Ranker(torch.nn.Module):
    def __init__(self, dim=52):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("scale", torch.ones(dim))
        self.layers = torch.nn.Sequential(torch.nn.Linear(dim, 64), torch.nn.LayerNorm(64),
                        torch.nn.SiLU(), torch.nn.Dropout(.15), torch.nn.Linear(64, 1))
        torch.nn.init.zeros_(self.layers[-1].weight)
        torch.nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        correction = self.layers(((x-self.mean) / self.scale).clamp(-5,5)).squeeze(-1)
        return x[...,0] + 3 * torch.tanh(correction / 3)


class Matcher52:
    def __init__(self, preparing=False):
        if not preparing:
            freeze=read(ROOT/"frozen.json")
            for name, digest in freeze["files"].items():
                assert sha(ROOT/name)==digest, name
        self.parent = ProposalMatcher51()
        self.detector = DenseHead().cuda().eval()
        self.detector.load_state_dict(torch.load(ROOT/"detector.pt",weights_only=True,map_location="cpu")["state"])
        if not preparing:
            self.ranker=Ranker().cuda().eval()
            self.ranker.load_state_dict(torch.load(ROOT/"rank.pt",weights_only=True,map_location="cpu")["state"])
            self.gate=freeze["policy"]["gate"]

    def bank(self, key, paths):
        paths=list(paths)
        if not paths:
            raise ValueError("At least one reference view is required")
        # The parent null-gallery check expects a fixed 72-view bank. Repeat
        # sparse references uniformly for its tensor layout; no new view is implied.
        fixed=[paths[(i*len(paths))//72] for i in range(72)]
        self.parent.bank(key, fixed)

    @torch.inference_mode()
    def describe(self, rgb, original, prob, expand=True):
        small = cv2.resize(rgb,(SIDE,SIDE))
        maps = pyramid(self.parent.query,tensor(small)[None].cuda())
        raw = self.detector(*maps)[0]
        expanded=dense_candidates(raw,original,prob) if expand else list(original)
        if not expanded:
            return expanded, None, None
        desc=self.parent.describe(rgb,expanded,prob)
        return expanded, desc, center_support(raw,expanded)

    def evidence(self, desc, support, key):
        features, _ = self.parent.evidence(desc,key)
        return torch.cat((features,support),dim=1)

    @torch.inference_mode()
    def analyze(self,rgb,previous_proposals,prob,key,expand=True):
        props,desc,support=self.describe(rgb,previous_proposals,prob,expand=expand)
        if not props:
            return dict(proposals=[], scores=[], index=None, legacy_count=0)
        x=self.evidence(desc,support,key)
        scores=self.ranker(x).sigmoid().cpu().tolist()
        i=int(np.argmax(scores))
        return dict(proposals=props,scores=scores,index=i if scores[i]>=self.gate else None,
                    legacy_count=len(previous_proposals))

