"""Retrieve the one original that did not already exist in v52. No upload or telemetry."""
import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
STACK = "https://upload.wikimedia.org/wikipedia/commons/6/63/Briques_de_Lego_et_Duplo_empil%C3%A9es_.jpg"
EXPECTED = "8fd2a58796beb6184454a6bd6413f90d274fb242e29efa3d4be9e7001b951391"

def main():
    target = HERE / "sources/stack.png"
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == EXPECTED:
        print("Verified existing RGB photo")
        return
    request = Request(STACK,headers={"User-Agent":"BrickPhotoResearch/1.0 (local research)"})
    with urlopen(request,timeout=30) as response, Image.open(BytesIO(response.read())) as raw:
        rgb = ImageOps.exif_transpose(raw).convert("RGB")
        rgb.thumbnail((1000,1000))
        stream = BytesIO()
        Image.frombytes("RGB",rgb.size,rgb.tobytes()).save(stream,format="PNG")
    encoded = stream.getvalue()
    if hashlib.sha256(encoded).hexdigest() != EXPECTED:
        raise ValueError("Photo encoding or source changed. Verify source and dimensions before reuse.")
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(encoded)

if __name__=="__main__":
    main()
