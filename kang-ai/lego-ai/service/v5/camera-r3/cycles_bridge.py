"""Run the installed Blender in a clean process. Only the stage CAD and camera pose leave the worker."""
import io, json, os, re, subprocess, tempfile
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
BLENDER = Path.home() / "blender/blender-4.2.1-linux-x64/blender"
RUNTIME = HERE.parent / "runtime/camera-r3"

class RendererError(RuntimeError):
    pass

def gpu_bus():
    ident = subprocess.check_output(
        ["nvidia-smi", "-i", "1", "--query-gpu=uuid,pci.bus_id", "--format=csv,noheader"],
        text=True, timeout=10).strip()
    uid, bus = [v.strip() for v in ident.split(",")]
    if uid != os.environ["RIBOO_GPU_UUID"] or uid != os.environ["CUDA_VISIBLE_DEVICES"]:
        raise RendererError("Physical GPU 1 UUID mismatch")
    m = re.fullmatch(r"[0-9a-f]{4,8}:([0-9a-f]{2}:[0-9a-f]{2})[.][0-7]", bus.lower())
    if not m:
        raise RendererError("Unexpected PCI bus id")
    return m.group(1)

def invoke(pci, job, timeout):
    env = os.environ.copy()
    for name in ("PYTHONHOME","PYTHONPATH","NOTIFY_SOCKET","BLENDER_USER_SCRIPTS","BLENDER_SYSTEM_SCRIPTS"):
        env.pop(name,None)
    env.update(RIBOO_RENDER_PCI=pci, PYTHONNOUSERSITE="1")
    if "RIBOO_PRE_GPU_LD" in env:
        previous=env.pop("RIBOO_PRE_GPU_LD")
        if previous:
            env["LD_LIBRARY_PATH"]=previous
        else:
            env.pop("LD_LIBRARY_PATH",None)
    args=[str(BLENDER),"-b","--factory-startup","--disable-autoexec","-t","2",
          "--python-exit-code","2","-P",str(HERE/"cycles_v5.py"),"--",str(job)]
    try:
        proc=subprocess.run(args,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,env=env,cwd=HERE,timeout=timeout)
    except (OSError,subprocess.TimeoutExpired) as e:
        raise RendererError("Blender launch failed or timed out") from e
    out=proc.stdout.decode(errors="replace")
    marker="[R3 OPTIX OK] "+pci+" "
    selected=next((s for s in out.splitlines() if s.startswith(marker)),None)
    if proc.returncode or not selected:
        print("Blender startup/render log:",out[-1800:],flush=True)
        raise RendererError("No verified Cycles OptiX device or Blender failed")
    return selected

def start():
    if not BLENDER.is_file() or not os.access(BLENDER,os.X_OK):
        raise RendererError("Missing executable "+str(BLENDER))
    pci=gpu_bus()
    print(invoke(pci,"--devices-only",45),flush=True)
    return pci

def render(stage,pose,pci):
    if not re.fullmatch(r"(?:truck|helicopter)-[0-9]{2}",stage):
        raise RendererError("Unknown CAD")
    cad=HERE/"cad"/(stage+".npz")
    with tempfile.TemporaryDirectory(prefix="reference-",dir=RUNTIME) as tmp:
        dest=Path(tmp)/"reference.png"
        job=Path(tmp)/"job.json"
        job.write_text(json.dumps([dict(cad=str(cad),views=[dict(pose=pose,dest=str(dest))])],
                                   allow_nan=False),encoding="utf8")
        invoke(pci,job,75)
        if not dest.is_file() or dest.stat().st_size > 2*1024*1024:
            raise RendererError("Missing reference output")
        data=dest.read_bytes()
        with Image.open(io.BytesIO(data),formats=("PNG",)) as image:
            if image.mode!="RGB" or image.size!=(512,512):
                raise RendererError("Unexpected reference dimensions")
            image.load()
            extrema=image.getextrema()
            if max(hi-lo for lo,hi in extrema)<3:
                raise RendererError("Empty reference output")
        return data

