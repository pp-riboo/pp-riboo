import base64,json,socket,struct,tempfile,threading,unittest
from pathlib import Path
from unittest.mock import patch
import bridge

class BridgeTest(unittest.TestCase):
    def test_protocol(self):
        for state,score,want in [('NORMAL',.46,'normal'),('ERROR',.47,'error'),('RETAKE',None,'retake'),('UNAVAILABLE',None,'unavailable'),('ERROR',.15,'unavailable')]:
            with tempfile.TemporaryDirectory(dir='/tmp') as d, socket.socket(socket.AF_UNIX) as sock, patch.object(bridge,'CAM',Path(d)/'photo.sock'):
                sock.bind(str(bridge.CAM))
                sock.listen(1)
                def serve():
                    with sock.accept()[0] as conn,conn.makefile('rb') as f:
                        a,b=struct.unpack('!II',f.read(8))
                        stage=f.read(a).decode()
                        if f.read(b)!=b'photo':
                            return
                        data=dict(state=state,stage=stage,product='31146',error_score=score,model='v5_binary-e25',threshold=.47)
                        conn.sendall(json.dumps(data).encode()+b'\n')
                t=threading.Thread(target=serve,daemon=True)
                t.start()
                self.assertEqual(bridge.infer(dict(product='31146',step_id='truck-01',image=base64.b64encode(b'photo'))),want)
                t.join(1)

if __name__=='__main__':
    unittest.main()
