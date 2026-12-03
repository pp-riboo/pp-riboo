"""Local neural guide server. All image inference stays on this PC."""
from pathlib import Path
import os,subprocess,sys
root=Path(__file__).resolve().parents[1];data=root/'server/var-guide39';data.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,DATA_DIR=str(data),DATABASE_URL='sqlite:///'+(data/'guide.sqlite3').as_posix(),ENABLE_GUIDE_ASSIST='true',ENABLE_PHOTO_ALIGNMENT='true',ENABLE_COMET_AI='true',ENABLE_CAR_AI='true',CAR_AI_VERSION='v35',ENABLE_FIXTURES='true',
         ENABLE_RESEARCH_MODELS='false',ENABLE_EXPERIMENTAL_OMR='false',APP_ENV='development',HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
cmd=[sys.executable,'-m','uvicorn','app.main:app','--app-dir','server','--host','127.0.0.1','--port','8039','--no-access-log']
if '--background' in sys.argv:
    with (root/'tmp/guide39-server.log').open('ab') as log:p=subprocess.Popen(cmd,cwd=root,env=env,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
    print('Local AI guide server started on 8039; PID',p.pid)
else:raise SystemExit(subprocess.call(cmd,cwd=root,env=env))
