"""Start the local-only 31146 photo guide for this project's Android emulator."""
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if __name__ == "__main__":
    from public_render import BANK, prepare
    if not BANK.is_file():
        prepare()
    data = HERE / "private/server"
    data.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, DATA_DIR=str(data), DATABASE_URL="sqlite:///" + (data / "guide.sqlite3").as_posix(),
               PHOTO_PYTHON=os.environ.get("PHOTO_PYTHON",sys.executable), APP_ENV="development", STORAGE_BACKEND="local", ENABLE_GUIDE_ASSIST="true",
               ALLOW_CAPTURE_RETENTION="false", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               WANDB_MODE="disabled", DO_NOT_TRACK="1")
    raise SystemExit(subprocess.call([sys.executable, "-m", "uvicorn", "team_demo:app", "--app-dir", str(HERE),
                                      "--host", "127.0.0.1", "--port", "8062", "--no-access-log"],
                                     cwd=ROOT, env=env))
