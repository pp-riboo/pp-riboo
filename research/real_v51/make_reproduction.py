"""Create an independent working copy of the v51 experiment with a console-only fix."""
import ast
import json
import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
EXPECTED_TRAIN = "d4b9678ac1dfb13bd516f8dc925751b31d811960cdb8e1426593a07f95140b9c"
OLD = "    print(json.dumps(summary),flush=True)"
NEW = '    print((ROOT / "development.json").read_text(encoding="utf-8"), flush=True)'


def create_working_copy(destination):
    training = (SOURCE / "train.py").read_bytes()
    if hashlib.sha256(training).hexdigest() != EXPECTED_TRAIN:
        raise ValueError("Unexpected original training script")
    original = training.decode("utf-8")
    if original.count(OLD) != 1:
        raise ValueError("Expected exactly one final console summary")
    destination.mkdir(exist_ok=False)
    for name in ("runtime51.py", "prepare.py", "extra_real.py", "lock_training.py", "verify.py"):
        shutil.copyfile(SOURCE / name, destination / name)
    (destination / "train.py").write_bytes(original.replace(OLD, NEW).encode("utf-8"))


def test_console():
    import numpy as np
    import subprocess

    with tempfile.TemporaryDirectory(dir=SOURCE) as temp:
        work = Path(temp) / "clean"
        create_working_copy(work)
        names = ast.parse((work / "train.py").read_text(encoding="utf-8"))
        main = next(node for node in names.body if isinstance(node, ast.FunctionDef) and node.name=="main")
        # Use the same serializer that writes development.json during normal training.
        save_module = ast.parse((SOURCE.parent / "target_v50/common50.py").read_text(encoding="utf-8"))
        save_fn = next(node for node in save_module.body if isinstance(node, ast.FunctionDef) and node.name=="write")
        namespace = {"Path": Path, "np": np, "json": json}
        exec(compile(ast.Module(body=[save_fn], type_ignores=[]), "<result serializer>", "exec"),namespace)
        namespace["write"](work / "development.json", {"count": np.int64(17), "ok": np.bool_(True)})
        snippet = "from pathlib import Path\nROOT = Path.cwd()\n" + ast.unparse(main.body[-1])
        run = subprocess.run([sys.executable, "-X", "utf8", "-c", snippet], cwd=work,
                             capture_output=True, text=True, check=True)
        assert json.loads(run.stdout) == {"count":17, "ok":True}
        assert not run.stderr
    print("Patched console emitted saved NumPy scalar results; child exit code 0.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--test-console"]:
        test_console()
    elif len(sys.argv) == 1:
        destination = SOURCE.parent / "real_v51_reproduction"
        create_working_copy(destination)
        print("Created research/real_v51_reproduction.")
    else:
        raise SystemExit("Usage: make_reproduction.py [--test-console]")
