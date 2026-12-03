"""Verify frozen data, reproducible metrics, and identical baseline preprocessing."""
import torch
from evaluate import aggregate, check_lock
from data import signature
from router import HERE,R,Encoders,LABELS,digest,load_head,predict_probs,read,read_image,resize
from model import tensor


def main():
    check_lock()
    records = read(HERE/"manifest.json")["rows"]
    groups, pixels = {}, set()
    for row in records:
        assert groups.setdefault(row["group"],row["split"])==row["split"]
        pixel, phash = signature(read_image(R/row["path"]))
        assert pixel==row["pixels"] and format(phash,"016x")==row["phash"] and pixel not in pixels
        pixels.add(pixel)
    for role in ("train","dev"):
        assert all(any(r["split"]==role and r["label"]==label for r in records) for label in LABELS)
        assert any(r["split"]==role and r["bbox"] for r in records)
    for prefix,extname in (("","category_v55_eval"),("scene-","category_v55_scenecheck")):
        report_file = HERE/(prefix+"evaluation.json")
        if prefix and not report_file.exists():
            continue
        ext = R/extname
        report = read(report_file)
        pred_file = HERE/(prefix+"predictions.json")
        assert digest(pred_file)==report["predictions_sha256"]
        pred = read(pred_file)
        assert pred["model_lock"]==digest(HERE/"frozen.json") and pred["external_lock"]==digest(ext/"frozen.json")
        frozen = read(ext/"frozen.json")
        for name in ("inputs.json","labels.json"):
            assert digest(ext/name)==frozen["files"][name]
        for r in read(ext/"inputs.json"):
            assert digest(ext/r["image"])==r["sha256"]
        removed = set(report["excluded_near_duplicates"])
        assert removed=={r["id"] for r in pred["near_training"]}
        rows = [r for r in pred["rows"] if r["id"] not in removed]
        answers = {r["id"]:r for r in read(ext/"labels.json")}
        stats = aggregate(rows, answers)
        assert stats["metrics"]==report["metrics"] and stats["paired"]==report["paired"]
    torch.set_num_threads(3)
    encoder = Encoders("cpu")
    image = read_image(R/next(r["path"] for r in records if r["split"]=="dev" and r["bbox"]))
    with torch.inference_mode():
        x,g,linear,tuned = encoder.batch([image])
        before = tensor(resize(image))[None]
        assert torch.allclose(linear,encoder.linear(before),atol=1e-4)
        assert torch.allclose(tuned,encoder.tuned(before),atol=1e-4)
        assert g.abs().max()==0
        for name in ("paired","whole"):
            prob = predict_probs(load_head("cpu",name),x,linear,tuned)
            assert prob.shape==(1,3) and torch.isfinite(prob).all() and abs(prob.sum().item()-1)<1e-5
    print("Locked inputs, model lineage, split groups, baseline parity and CPU inference verified.")


if __name__ == "__main__":
    main()
