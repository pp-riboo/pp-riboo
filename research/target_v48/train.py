"""Train a scene-wise selector; choose epoch and gate on disjoint dev objects."""
from runtime48 import *
import time


def pad_scenes(cache, rows):
    maximum = max(1, max(r['end']-r['start'] for r in rows))
    x = torch.zeros(len(rows), maximum, FEATURE_DIM, device='cuda')
    valid = torch.zeros(len(rows), maximum, dtype=torch.bool, device='cuda')
    positive = torch.zeros_like(valid)
    geometry = torch.zeros(len(rows), maximum, 2, device='cuda')
    for i, row in enumerate(rows):
        start, end = row['start'], row['end']
        n = end-start
        x[i, :n] = cache['features'][start:end].cuda().float()
        positive[i, :n] = cache['quality'][start:end].cuda() >= .5
        geometry[i, :n] = cache['mask_quality'][start:end].cuda()
        valid[i, :n] = True
    return x, valid, positive, geometry


def loss_for(model, data, indices):
    x, valid, positive, geometry = [a[indices] for a in data]
    logits, predicted_geometry = model(x)
    z = torch.cat([logits.masked_fill(~valid, -1e4), logits.new_zeros((len(x), 1))], -1)
    good = torch.cat([positive, ~positive.any(1, keepdim=True)], -1)
    listwise = torch.logsumexp(z, -1) - torch.logsumexp(z.masked_fill(~good, -1e4), -1)
    auxiliary = F.binary_cross_entropy_with_logits(predicted_geometry, geometry, reduction='none').mean(-1)
    auxiliary = (auxiliary*valid).sum(-1)/valid.sum(-1).clamp(min=1)
    return (listwise + .25*auxiliary).mean()


@torch.inference_mode()
def predict(model, data):
    model.eval()
    results = []
    for ids in torch.arange(len(data[0]), device='cuda').split(128):
        logits, _ = model(data[0][ids])
        results.append(scene_probabilities(logits, data[1][ids]).cpu().numpy())
    return np.concatenate(results)


def measure(rows, cache, probabilities, gate, baseline=False):
    correct = wrong = absent = abstained = 0
    real = []
    per_kind = {}
    for i, row in enumerate(rows):
        start, end = row['start'], row['end']
        if baseline:
            values = cache['cosines'][start:end].numpy()
            k = int(values.argmax()) if len(values) else None
            accepted = k is not None and values[k] >= .5030017197132111
        else:
            values = probabilities[i, :end-start]
            k = int(values.argmax()) if len(values) else None
            accepted = k is not None and values[k] >= gate and values[k] > probabilities[i, -1]
        q = float(cache['quality'][start+k]) if accepted else 0.
        correct += q >= .5
        wrong += bool(accepted and q < .5)
        absent += bool(accepted and not row['present'])
        abstained += not accepted
        if row['kind'] == 'real':
            real.append(q)
        p = per_kind.setdefault(row['kind'], dict(count=0, correct=0, wrong=0, abstained=0))
        p['count'] += 1
        p['correct'] += int(q >= .5)
        p['wrong'] += int(accepted and q < .5)
        p['abstained'] += int(not accepted)
    return dict(count=len(rows), correct=int(correct), wrong=int(wrong), absent_accepted=int(absent),
                abstained=int(abstained), real_iou=float(np.mean(real)), per_kind=per_kind)


def main():
    assert not (V48/'frozen.json').exists()
    setup(4802)
    protocol = read(V48/'protocol.json')
    manifest = read(V48/'manifest.json')
    cache = torch.load(V48/'data.pt', weights_only=True)
    assert sha(V48/'data.pt') == manifest['cache_sha256']
    for name, digest in manifest['sources'].items():
        assert sha(V48/name) == digest
    rows = {role: [r for r in manifest['rows'] if r['role'] == role]
            for role in ['train', 'selection', 'calibration']}
    data = {role: pad_scenes(cache, rr) for role, rr in rows.items()}
    tr = torch.arange(len(rows['train']), device='cuda')
    dv = torch.arange(len(rows['selection']), device='cuda')
    mean = data['train'][0][data['train'][1]].mean(0)
    std = data['train'][0][data['train'][1]].std(0).clamp(min=.05)
    baseline = {role: measure(rr, cache, None, None, True) for role, rr in rows.items() if role != 'train'}
    write(V48/'baseline-development.json', baseline)
    predictions = []
    models = []
    for seed in protocol['model_seeds']:
        setup(seed)
        model = ChoiceNet().cuda()
        model.mean.copy_(mean)
        model.std.copy_(std)
        initial = old.snap(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.001)
        best = float('inf')
        history = []
        steps = 0
        start_time = time.monotonic()
        for epoch in range(1, protocol['epochs']+1):
            model.train()
            losses = []
            for indices in tr[torch.randperm(len(tr), device='cuda')].split(64):
                loss = loss_for(model, data['train'], indices)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
                optimizer.step()
                steps += 1
                losses.append(float(loss.detach()))
            model.eval()
            with torch.inference_mode():
                validation = sum(float(loss_for(model, data['selection'], indices))*len(indices)
                                 for indices in dv.split(128))/len(dv)
            history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), selection_loss=validation))
            if validation < best:
                best = validation
                torch.save(dict(state=old.snap(model), dimension=FEATURE_DIM, epoch=epoch), V48/f'model-{seed}.pt')
            if epoch % 20 == 0:
                print('v48 scene GPU training', seed, epoch, 'selection loss', round(validation, 4), flush=True)
        checkpoint = torch.load(V48/f'model-{seed}.pt', weights_only=True)
        model.load_state_dict(checkpoint['state'])
        predictions.append(predict(model, data['calibration']))
        write(V48/f'history-{seed}.json', history)
        models.append(dict(seed=seed, path=f'model-{seed}.pt', sha256=sha(V48/f'model-{seed}.pt'),
                           selected_epoch=checkpoint['epoch'], epochs=protocol['epochs'], steps=steps,
                           parameters=sum(p.numel() for p in model.parameters()),
                           changed_tensors=sum(not torch.equal(initial[k], value.cpu())
                                               for k, value in model.state_dict().items()),
                           seconds=time.monotonic()-start_time))
    ensemble = np.mean(predictions, axis=0)
    reference = baseline['calibration']
    grid = []
    for gate in protocol['gate_grid']:
        result = measure(rows['calibration'], cache, ensemble, gate)
        result.update(gate=gate, eligible=result['correct'] >= .95*reference['correct']
                      and result['real_iou'] >= reference['real_iou']-.03
                      and result['wrong'] <= reference['wrong']
                      and result['absent_accepted'] <= reference['absent_accepted'])
        result['objective'] = result['correct']-2*result['wrong']
        grid.append(result)
    eligible = [r for r in grid if r['eligible']]
    chosen = max(eligible or grid, key=lambda r: (r['objective'], r['correct'], r['gate']))
    development = dict(policy=chosen, constraints_satisfied=bool(eligible), baseline=reference, grid=grid,
                       mean_probability_seed_std=float(np.std(predictions, axis=0).mean()),
                       calibration_rows=len(rows['calibration']), test_read=False)
    write(V48/'development.json', development)
    write(V48/'training.json', dict(models=models, gpu=torch.cuda.get_device_name(), frozen_cnn=True,
                                    cnn_parent='v47', trained_component='target candidate choice and coverage/purity heads',
                                    scene_counts={k: len(v) for k, v in rows.items()}, test_read=False,
                                    app_applied=False))
    sources = ['runtime48.py', 'scenes48.py', 'prepare.py', 'train.py']
    write(V48/'frozen.json', dict(models=models, policy=chosen, constraints_satisfied=bool(eligible),
                                v47_model_sha256=protocol['parent_sha256'],
                                sources={p: sha(V48/p) for p in sources},
                                protocol_sha256=sha(V48/'protocol.json'),
                                manifest_sha256=sha(V48/'manifest.json'),
                                development_sha256=sha(V48/'development.json'),
                                selection_sha256=sha(RESEARCH/'target_v48_eval/selection-frozen.json'),
                                test_images_read=False, app_applied=False))
    print('V48 MODEL AND POLICY FROZEN', chosen, flush=True)


if __name__ == '__main__':
    main()
