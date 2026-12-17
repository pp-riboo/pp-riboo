"""Read-only preflight. Run with /usr/bin/python3 -B; no model or CUDA allocation."""
import importlib.metadata as metadata
import shutil
import subprocess
import sys

print("Python", sys.version.split()[0], sys.executable)
for name in ("torch", "torchvision", "transformers", "numpy", "Pillow", "opencv-python",
             "rfdetr", "bpy", "timm", "safetensors"):
    try:
        print(name, metadata.version(name))
    except metadata.PackageNotFoundError:
        print(name, "not found in package metadata")
print("Blender CLI", shutil.which("blender") or "not found")
if shutil.which("nvidia-smi"):
    subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                    "--format=csv"], check=False, timeout=10)
else:
    print("nvidia-smi not found")
