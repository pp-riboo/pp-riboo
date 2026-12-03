"""Check matched outcomes, frozen weights, non-deployment and source separation."""
import hashlib
import json
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    training = RESEARCH/"assembled_photos58/train-dev.json"
    held = RESEARCH/"assembled_photos58/test.json"
    release = read(RESEARCH/"part_shape58/release.json")
    assert sha(training) == release["new_train_dev_sha256"]
    groups = {r["group"] for r in read(training)["photos"]}
    for r in read(held)["photos"]:
        assert r["group"] not in groups and r["split"]=="test"
        path = held.parent/r["path"]
        assert sha(path)==r["sha256"]
        with Image.open(path) as image:
            assert not image.getexif()
    locks = {key:sha(RESEARCH/d/"model.pt") for key,d in
             (("v57","assembled_part_model57"),("v58","part_shape58"))}
    for name in ("new-photographer","actual-manual","previous-bricks","previous-manual","development"):
        record=read(HERE/f"{name}-results.json")
        assert record["model_sha256"]==locks
        assert all(h==sha(HERE/f) for f,h in record["code_sha256"].items())
        for frame in record["frames"]:
            for values in frame["outputs"].values():
                c=values["counts"]
                assert 0<=c["correct_manual_candidates"]<=c["id_and_location"]<=c["located"]<=c["reviewed"]
                hits=list(values["correct_pairs"].values())
                assert len(set(hits))==len(hits)==c["id_and_location"]
    print("Source groups, photo metadata, weight/code hashes and one-to-one counts verified.")


if __name__=="__main__":
    main()
