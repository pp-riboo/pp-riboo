"""GPU pilot: challenge the best legacy LEGO region with the new detector's best region.

Uses only the existing v52 train/selection/calibration feature cache. No test
input is needed. Labels only enter training for candidates with reviewed support.
"""
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "v52_detector"
sys.path.insert(0, str(PARENT))
from runtime52 import Ranker


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair_features(normalized, logits, new, old):
    delta = normalized[new] - normalized[old]
    return torch.cat((delta, normalized[new], logits[new, None], logits[old, None]), dim=-1)


def ranking(logits, row):
    start, end = row["start"], row["end"]
    middle = start + row["base_count"]
    old = torch.argsort(logits[start:middle], descending=True) + start
    new = torch.argsort(logits[middle:end], descending=True) + middle
    return new, old


def train_pairs(rows, data, logits):
    new_ids, old_ids, targets, weights = [], [], [], []
    usable, quality = data["usable"].tolist(), data["iou"].tolist()
    contributing = 0
    for row in rows:
        new, old = ranking(logits, row)
        pairs = []
        for n in new[:8].tolist():
            for o in old[:8].tolist():
                if usable[n] and usable[o] and (quality[n] >= .5) != (quality[o] >= .5):
                    pairs.append((n, o, float(quality[n] >= .5)))
        if pairs:
            contributing += 1
            for n, o, target in pairs:
                new_ids.append(n)
                old_ids.append(o)
                targets.append(target)
                weights.append(1 / len(pairs))
    if not targets or min(targets) == max(targets):
        raise ValueError("Both outcomes of a reviewed candidate contest are required")
    return [torch.tensor(values, device="cuda") for values in (new_ids, old_ids, targets, weights)], contributing


@torch.no_grad()
def evaluate(rows, data, model, normalized, logits, gate):
    names = ("old_only", "v52_A", "challenger")
    counts = {name: dict(top_correct=0, accepted_correct=0, accepted_wrong=0, held=0) for name in names}
    for row in rows:
        new, old = ranking(logits, row)
        all_best = int(logits[row["start"]:row["end"]].argmax()) + row["start"]
        incumbent = int(old[0]) if len(old) else all_best
        pick = incumbent
        if len(new) and len(old):
            f = pair_features(normalized, logits, new[:1], old[:1])
            if float(model(f).item()) > 0:
                pick = int(new[0])
        for name, index in zip(names, (incumbent, all_best, pick)):
            correct = data["iou"][index].item() >= .5
            accepted = logits[index].sigmoid().item() >= gate
            count = counts[name]
            count["top_correct"] += int(correct)
            count["accepted_correct"] += int(accepted and correct)
            count["accepted_wrong"] += int(accepted and not correct)
            count["held"] += int(not accepted)
    return dict(requests=len(rows), methods=counts)


def main():
    if (HERE/"challenger.pt").exists() or (HERE/"report.json").exists():
        raise FileExistsError("Preserve the completed pilot")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.manual_seed(5301)
    freeze = read(PARENT/"frozen.json")
    data_lock = read(PARENT/"rank-data-lock.json")
    expected = {n: data_lock["files"][n] for n in ("rank-data.pt", "rank-rows.json")}
    expected["rank.pt"] = freeze["files"]["rank.pt"]
    for name, checksum in expected.items():
        if digest(PARENT/name) != checksum:
            raise ValueError(f"Changed v52 input: {name}")
    rows = read(PARENT/"rank-rows.json")
    splits = {r["role"] for r in rows}
    assert splits == {"train","selection","calibration"}
    scene_splits = {}
    for row in rows:
        assert scene_splits.setdefault(row["scene"], row["role"]) == row["role"]
    data = torch.load(PARENT/"rank-data.pt", map_location="cpu", weights_only=True)
    x = data["x"].cuda()
    parent = Ranker().cuda().eval()
    parent.load_state_dict(torch.load(PARENT/"rank.pt", map_location="cpu", weights_only=True)["state"])
    with torch.no_grad():
        logits = parent(x)
        normalized = ((x - parent.mean) / parent.scale).clamp(-5,5)
    training = [r for r in rows if r["role"] == "train"]
    (new, old, labels, weights), contributing = train_pairs(training, data, logits)
    X = pair_features(normalized, logits, new, old)
    # Each contributing query has equal total weight; positive/negative classes
    # are balanced on training queries only.
    for label in (0, 1):
        mask = labels == label
        weights[mask] = weights[mask] / weights[mask].sum() / 2
    model = nn.Sequential(nn.Linear(X.shape[1], 32), nn.SiLU(), nn.Linear(32, 1)).cuda()
    initial = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.005)
    # One fixed run. The parent gate and the pair decision threshold (zero
    # logit) are specified before reporting either development partition.
    steps = 64
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = (nn.functional.binary_cross_entropy_with_logits(
            model(X).flatten(), labels, reduction="none") * weights).sum()
        loss.backward()
        optimizer.step()
    changed = sum(not torch.equal(a,p) for a,p in zip(initial,model.parameters()))
    assert changed and torch.isfinite(loss)
    model.eval()
    gate = freeze["policy"]["gate"]
    metrics = {}
    for role in ("selection", "calibration"):
        group = [r for r in rows if r["role"] == role]
        metrics[role] = evaluate(group, data, model, normalized, logits, gate)
        metrics[role]["by_domain"] = {domain: evaluate([r for r in group if r["domain"] == domain],
            data, model, normalized, logits, gate) for domain in sorted({r["domain"] for r in group})}
    state = {k:v.detach().cpu() for k,v in model.state_dict().items()}
    torch.save(dict(state=state, input_dim=X.shape[1], parent_sha256=expected["rank.pt"]), HERE/"challenger.pt")
    report = dict(device=torch.cuda.get_device_name(), seed=5301, steps=steps, changed=changed,
        inputs=expected, training_requests=len(training), contributing_requests=contributing,
        pairs=len(labels), challenger_correct_pairs=int(labels.sum().item()), gate=gate,
        weights_sha256=digest(HERE/"challenger.pt"), metrics=metrics,
        final_test_used=False, app_applied=False, scope="development only; region ranking, not assembly error detection")
    (HERE/"report.json").write_text(json.dumps(report,indent=2), encoding="utf-8")
    print(json.dumps({k:{"requests":v["requests"],"methods":v["methods"]} for k,v in metrics.items()}))


if __name__ == "__main__":
    main()
