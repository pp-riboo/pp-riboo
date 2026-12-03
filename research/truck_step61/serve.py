"""Start the local-only 31146 photo guide for this project's Android emulator."""
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if __name__ == "__main__":
    if not (HERE / "private/site-anchors.npz").is_file():
        raise SystemExit("Prepare the reviewed reference features in the local private directory first.")
    data = HERE / "private/server"
    data.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, DATA_DIR=str(data), DATABASE_URL="sqlite:///" + (data / "guide.sqlite3").as_posix(),
               APP_ENV="development", STORAGE_BACKEND="local", ENABLE_GUIDE_ASSIST="true",
               ALLOW_CAPTURE_RETENTION="false", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               WANDB_MODE="disabled", DO_NOT_TRACK="1")
    raise SystemExit(subprocess.call([sys.executable, "-m", "uvicorn", "app.main:app", "--app-dir", "server",
                                      "--host", "127.0.0.1", "--port", "8061", "--no-access-log"],
                                     cwd=ROOT, env=env))
