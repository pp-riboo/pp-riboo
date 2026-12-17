import subprocess as sp, os, time, tempfile, secrets, socket, pathlib, pymysql
import service, publish
with tempfile.TemporaryDirectory(dir="/tmp") as d:
    os.chdir(d)
    password=secrets.token_urlsafe(28)
    args=['mysqld','--no-defaults','--basedir=/usr/local/mysql','--datadir='+d+'/data']
    sp.run([*args,'--initialize-insecure'],check=True,stderr=sp.DEVNULL)
    sp.run(['openssl','req','-x509','-newkey','rsa:2048','-nodes','-subj','/CN=localhost','-addext','subjectAltName=IP:127.0.0.1','-keyout','key.pem','-out','cert.pem','-days','1'],check=True,stderr=sp.DEVNULL)
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        port=s.getsockname()[1]
    open('init','w').write("ALTER USER 'root'@'localhost' IDENTIFIED BY '"+password+"';\nCREATE DATABASE riboo;\n")
    proc=sp.Popen([*args,'--mysqlx=OFF','--bind-address=127.0.0.1','--port='+str(port),'--socket='+d+'/mysql.sock','--pid-file='+d+'/pid','--init-file='+d+'/init','--ssl-key='+d+'/key.pem','--ssl-cert='+d+'/cert.pem','--ssl-ca='+d+'/cert.pem'],stderr=open('log','w'))
    try:
        for i in range(100):
            if proc.poll() is not None or 'ready for connections' in open('log').read(): break
            time.sleep(0.1)
        if proc.poll() is not None: raise RuntimeError(open('log').read()[-1400:])
        original=service.pymysql.connect
        def connect(**kw):
            kw["port"]=port
            return original(**kw)
        service.pymysql.connect=connect
        service.CA=d+'/cert.pem'
        cfg=dict(host='127.0.0.1', password=secrets.token_urlsafe(34)+'aA1!',api_key=secrets.token_urlsafe(32))
        data=pathlib.Path(service.__file__).with_name('guide-library.json').read_bytes()
        rows=service.rows(service.validate(data))
        for _ in range(2): publish.provision(cfg, rows,"root",password)
        service.settings=lambda:cfg
        service.storage=lambda cfg:(None,None)
        service.fetch=lambda *_:data
        app=service.production()
        with service.db(cfg) as conn,conn.cursor() as cur:
            cur.execute('SELECT COUNT(*) FROM riboo_guide_pilot')
            assert cur.fetchone()[0]==123
            cur.execute("SHOW STATUS LIKE 'Ssl_cipher'")
            print('TLS',cur.fetchone())
            try: cur.execute("DELETE FROM riboo_guide_pilot WHERE 1=0")
            except pymysql.err.OperationalError as e: assert e.args[0]==1142
            else: raise AssertionError("unexpected write grant")
        print("PASS MySQL, two publishes, 123 rows, startup and write denial")
    finally:
        if proc.poll() is None: proc.terminate()
        proc.wait(timeout=20)
