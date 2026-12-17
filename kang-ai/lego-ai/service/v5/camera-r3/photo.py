"""Riboo private 31146 camera stage. No network listener, persistent photos or model training."""
import io, json, os, signal, socket, struct, sys, time, traceback, warnings
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
import torch
import camera, cycles_bridge
HERE=Path(__file__).resolve().parent
SERVICE=HERE.parent
sys.path.insert(0,str(SERVICE/'worker-r1'))
import worker
from photo_client import ADDRESS, LIMIT

def decode(raw):
    with warnings.catch_warnings():
        warnings.simplefilter("error",Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(raw),formats=("PNG","JPEG")) as photo:
            w,h=photo.size
            if min(w,h)<128 or w*h>34000000 or max(w,h)>6*min(w,h) or getattr(photo,"n_frames",1)!=1:
                raise ValueError("photo dimensions")
            image=ImageOps.exif_transpose(photo).convert("RGB")
            return camera.c.canvas28(np.asarray(image),512)[0]

def png(frame):
    buf=io.BytesIO()
    Image.fromarray(frame).save(buf,format="PNG",compress_level=2)
    return buf.getvalue()

def read(conn):
    n,size=struct.unpack("!II",worker.read_exact(conn,8))
    if not 1<=n<=32 or not 0<size<=LIMIT:
        raise ValueError()
    stage=worker.read_exact(conn,n).decode("ascii")
    if stage not in camera.c.cfg["stages"]:
        raise ValueError()
    return stage,decode(worker.read_exact(conn,size))

@torch.inference_mode()
def process(model,stage,rgb,pci):
    begin=time.monotonic()
    info=dict(product="31146",stage=stage,renderer="blender_4.2.1_cycles_optix",validated=False,
              automatic_advance=False)
    mesh=camera.c.model37(stage)
    try:
        with torch.jit.optimized_execution(False):
            q=camera.infer(model,mesh,rgb)
    except (AssertionError,ValueError,np.linalg.LinAlgError):
        return dict(**info,state="RETAKE",reason="alignment_failed")
    info["alignment_ms"]=round(1000*(time.monotonic()-begin))
    if q["status"]!="READY":
        return dict(**info,state="RETAKE",reason=q["reason"])
    R,T,f=camera.unpack(q["pose"])
    if not np.isfinite(R).all() or not np.isfinite(T).all() or not np.isfinite(f):
        return dict(**info,state="RETAKE",reason="invalid_projection")
    render_start=time.monotonic()
    try:
        reference=cycles_bridge.render(stage,q["pose"],pci)
    except (cycles_bridge.RendererError,OSError,ValueError):
        traceback.print_exc()
        return dict(**info,state="UNAVAILABLE",reason="render_failure")
    info["render_ms"]=round(1000*(time.monotonic()-render_start))
    try:
        answer=worker.request(reference,png(rgb))
    except (OSError,ValueError):
        return dict(**info,state="UNAVAILABLE",reason="classifier_offline")
    if answer.get("state") not in ("NORMAL","ERROR"):
        return dict(**info,state="UNAVAILABLE",reason="classifier_failure")
    info.update(answer,total_ms=round(1000*(time.monotonic()-begin)))
    return info

def main():
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("One visible BF16 CUDA device required")
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=os.environ["RIBOO_GPU_UUID"]:
        raise RuntimeError("GPU mapping changed")
    expected={f"{kind}-{j:02}" for kind,n in (("truck",63),("helicopter",33)) for j in range(1,n+1)}
    if expected!=set(camera.c.cfg["stages"]) or not all((HERE/"cad"/(s+".npz")).is_file() for s in expected):
        raise RuntimeError("Incomplete CAD catalog")
    if not worker.ADDRESS.is_socket():
        raise RuntimeError("Start riboo-v5.service first")
    pci=cycles_bridge.start()
    print("Loading 31146 camera on GPU 1",torch.cuda.get_device_name(0),flush=True)
    model=torch.jit.load(str(HERE/"features.ts"),map_location="cuda:0").eval()
    ADDRESS.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    ADDRESS.parent.chmod(0o700)
    if ADDRESS.is_socket():
        ADDRESS.unlink()
    stopping=False
    def stop(*_):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as server:
        server.bind(str(ADDRESS))
        try:
            ADDRESS.chmod(0o600)
            server.listen(4)
            server.settimeout(1)
            target=os.environ.get("NOTIFY_SOCKET")
            if target:
                with socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM) as n:
                    n.connect("\0"+target[1:] if target.startswith("@") else target)
                    n.sendall(b"READY=1\nSTATUS=CAMERA R3 READY | 31146 | 96 CAD | GPU 1 | Cycles OptiX")
            print("CAMERA R3 READY | photo socket | Cycles OptiX",flush=True)
            while not stopping:
                try:
                    conn,_=server.accept()
                except socket.timeout:
                    continue
                with conn:
                    conn.settimeout(10)
                    try:
                        stage,rgb=read(conn)
                    except Exception:
                        result=dict(state="REJECTED",reason="invalid_input")
                    else:
                        try:
                            result=process(model,stage,rgb,pci)
                        except Exception:
                            traceback.print_exc()
                            result=dict(state="UNAVAILABLE",reason="processing_failure")
                            try:
                                conn.sendall(json.dumps(result).encode()+b"\n")
                            except OSError:
                                pass
                            raise
                        finally:
                            del rgb
                    try:
                        conn.sendall(json.dumps(result,allow_nan=False).encode()+b"\n")
                    except OSError:
                        pass
        finally:
            ADDRESS.unlink(missing_ok=True)
if __name__=="__main__":
    main()

