"""Account-local interface for the future outbound job consumer."""
from pathlib import Path
import json,socket,struct,sys
ADDRESS=Path.home()/"lego-ai/service/v5/runtime/camera-r2/photo.sock"
LIMIT=64*1024*1024
def request(stage,photo):
    tag=stage.encode("ascii")
    if not 1<=len(tag)<=32 or not 1<=len(photo)<=LIMIT:
        raise ValueError("Invalid request length")
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
        s.settimeout(180)
        s.connect(str(ADDRESS))
        s.sendall(struct.pack("!II",len(tag),len(photo))+tag)
        s.sendall(photo)
        with s.makefile("rb") as f:
            return json.loads(f.readline(8192))
if __name__=="__main__":
    if len(sys.argv)!=3:
        raise SystemExit("Expected stage ID and photo file")
    with Path(sys.argv[2]).open("rb") as f:
        print(json.dumps(request(sys.argv[1],f.read(LIMIT+1)),indent=2))

