"""Reuse our verified range downloader without writing to any earlier experiment."""
from pathlib import Path
import importlib.util
import shutil

ROOT = Path(__file__).resolve().parent
source = ROOT.parent / "lego_mad_v2" / "download_data.py"
spec = importlib.util.spec_from_file_location("mad_v3_range_downloader", source)
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
module.ROOT = ROOT
module.CATEGORIES = ("Scorpion", "Unicorn")

if __name__ == "__main__":
    (ROOT / "weights").mkdir(exist_ok=True)
    for filename in ("resnet18-f37072fd.pth", "LICENSE-torchvision.txt"):
        target = ROOT / "weights" / filename
        if not target.exists(): shutil.copyfile(ROOT.parent / "lego_mad_v2" / "weights" / filename, target)
    module.main()
