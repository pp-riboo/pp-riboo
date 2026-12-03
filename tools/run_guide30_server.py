"""Local-only sample guide server, with isolated project data and no access log."""
from pathlib import Path
import os,subprocess,sys
root=Path(__file__).resolve().parents[1]
data=root/'server/var-guide30';data.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,DATA_DIR=str(data),DATABASE_URL='sqlite:///'+(data/'guide.sqlite3').as_posix(),
         ENABLE_FIXTURES='true',ENABLE_RESEARCH_MODELS='false',ENABLE_EXPERIMENTAL_OMR='false',APP_ENV='development')
cmd=[sys.executable,'-m','uvicorn','app.main:app','--app-dir','server','--host','127.0.0.1','--port','8030','--no-access-log']
if '--background' in sys.argv:
    with (root/'tmp/guide30-server.log').open('ab') as log:
        p=subprocess.Popen(cmd,cwd=root,env=env,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
    print('Started local guide server on 8030; PID',p.pid)
else:
    raise SystemExit(subprocess.call(cmd,cwd=root,env=env))
