"""Local pair inference. Only the owning account can reach this Unix socket."""
import io, json, math, os, signal, socket, struct, sys, time
from pathlib import Path

ROOT = Path.home() / "lego-ai"
HOME = ROOT / "service/v5/runtime/pairs-v1"
ADDRESS = HOME / "v5.sock"
BEST = ROOT / "results/v5_binary/b68a7128c2cb_m4/best.pt"
LIMIT = 2 * 1024 * 1024

def read_exact(conn, size):
    data = bytearray()
    while len(data) < size:
        part = conn.recv(size - len(data))
        if not part:
            raise EOFError
        data.extend(part)
    return bytes(data)

def request(reference, query):
    """Each argument is 512x512 RGB PNG bytes. Reference must already be pose-aligned."""
    if not all(0 < len(x) <= LIMIT for x in (reference, query)):
        raise ValueError("Invalid size")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(30)
        s.connect(str(ADDRESS))
        s.sendall(struct.pack("!II", len(reference), len(query)) + reference + query)
        with s.makefile("rb") as fp:
            return json.loads(fp.readline(4096))

def notify():
    src = os.environ.get("NOTIFY_SOCKET")
    if src:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            s.connect("\0" + src[1:] if src.startswith("@") else src)
            s.sendall(b"READY=1\nSTATUS=V5 READY | GPU 1 | aligned RGB pairs | epoch 25 | threshold 0.47")

def main():
    import numpy as np
    import torch
    from PIL import Image
    sys.path.insert(0, str(ROOT / "training/v5_binary"))
    from model5 import Compare, backbone, MODEL, REV
    from data5 import code_hash
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Need one CUDA device with BF16")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != os.environ["RIBOO_GPU_UUID"]:
        raise RuntimeError("GPU mapping changed")
    print("Loading V5 on physical GPU 1", torch.cuda.get_device_name(0), flush=True)
    ck = torch.load(BEST, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    if not (cfg["experiment"] == "v5_binary" and cfg["model"] == MODEL and cfg["revision"] == REV
            and cfg["manifest"] == "b68a7128c2cb254fd8993f811c56ec503f9e25c8f400ddcf9710d3aa3906f859"
            and cfg["code"] == code_hash() and cfg["input_order"] == ["aligned_normal_CAD","query"]
            and ck["entry"]["epoch"] == 25 and ck["threshold"] == 0.47):
        raise RuntimeError("V5 checkpoint or source mismatch")
    net = Compare(backbone())
    net.restore(ck["model"])
    net.eval().requires_grad_(False).to("cuda:0")
    threshold = float(ck["threshold"])
    del ck
    def decode(raw):
        with Image.open(io.BytesIO(raw), formats=("PNG",)) as im:
            if im.size != (512,512) or im.mode != "RGB" or getattr(im, "n_frames", 1) != 1:
                raise ValueError("Invalid image")
            return np.array(im)
    @torch.inference_mode()
    def predict(pair):
        x = torch.from_numpy(pair[None]).to("cuda:0")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = net(x)
        score = logits.float().sigmoid().item()
        if not math.isfinite(score):
            raise RuntimeError("Non-finite model score")
        return dict(state="ERROR" if score >= threshold else "NORMAL",
                    error_score=score, threshold=threshold, model="v5_binary-e25")

    HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
    HOME.chmod(0o700)
    if ADDRESS.is_socket():
        ADDRESS.unlink()
    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(ADDRESS))
        try:
            ADDRESS.chmod(0o600)
            server.settimeout(1)
            server.listen(8)
            notify()
            print("V5 READY | GPU 1 | awaiting aligned pairs", flush=True)
            while not stopping:
                try:
                    conn, _ = server.accept()
                except socket.timeout:
                    continue
                with conn:
                    conn.settimeout(5)
                    try:
                        sizes = struct.unpack("!II", read_exact(conn, 8))
                        if not all(0 < size <= LIMIT for size in sizes):
                            raise ValueError("Invalid size")
                        pair = np.stack([decode(read_exact(conn, size)) for size in sizes])
                    except Exception:
                        result = dict(state="REJECTED", reason="invalid_pair")
                    else:
                        try:
                            result = predict(pair)
                        except Exception:
                            try:
                                conn.sendall(b'{"state":"UNAVAILABLE"}\n')
                            except OSError:
                                pass
                            raise
                    try:
                        conn.sendall(json.dumps(result, allow_nan=False).encode() + b"\n")
                    except OSError:
                        pass
        finally:
            ADDRESS.unlink(missing_ok=True)

if __name__ == "__main__":
    main()

