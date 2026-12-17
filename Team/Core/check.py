"""Check the real loopback transport and GPU forward calls using synthetic photos."""
from usb import BASE,Receiver
import contextlib,threading,io,http.client,json
def main():
    print("Loading v81 ...",flush=True)
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        import core92 as c
        e=c.boot()
    assert len(c.catalog())==96
    for stage,row in c.catalog().items():
        g=c.model37(stage)
        assert g.count==row['total'] and list(g.added)==row['slots']
        assert all(c.follow41(stage,s)['uid']==u for s,u in zip(row['slots'],row['ids']))
        assert c.angle40(stage)
    count=[0,0]
    def rf(*args):count[0]+=1
    def dino(*args):count[1]+=1
    e.detect.net.register_forward_hook(rf)
    e.detect.net.backbone[0].encoder.register_forward_hook(dino)
    with Receiver(e,0) as server:
        threading.Thread(target=server.serve_forever,daemon=True).start()
        def request(method,path,data=None,extra={},code=200):
            conn=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=60)
            try:
                conn.request(method,'/v81/'+path,data,{'X-Riboo':'guide-81',**extra})
                response=conn.getresponse()
                if response.status!=code:raise RuntimeError('Unexpected HTTP status '+str(response.status))
                return json.loads(response.read())
            finally:conn.close()
        try:
            for i,mode in enumerate(['first','angle','again']):
                count[:]=[0,0]
                ticket=request('GET','ready')['ticket']
                data=(BASE/'demo'/('%d.png'%i)).read_bytes()
                headers={'Content-Type':'image/png','X-Photo-Ticket':ticket,'X-Stage':'truck-14','X-View':mode}
                if i==2:headers['X-Location']=previous
                a=request('POST','inspect',data,headers)
                request('POST','inspect',data,headers,403)
                assert not a['automatic'] and a['guide'] and a['bindings']==c.rd(c.BIND)['binding']
                assert a['state']==['ANGLE','REVIEW','CLEARED'][i]
                assert i==0 or (a['overlay'] and a['part']=='T032' and a['design']=='87087')
                assert min(count)>0 and a['matched']>0
                previous=a['part']
                print(mode,a['state'],a['part'],'RF/DINO',count,flush=True)
        finally:server.shutdown()
    print('PASS - 96 stages loaded, 3 synthetic inputs, loopback USB protocol, replay blocked.')
if __name__=='__main__':main()
