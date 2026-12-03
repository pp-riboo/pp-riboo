"""Restore only missing published evaluation images and verify their frozen hashes."""
import hashlib
import tempfile
from pathlib import Path
from PIL import Image
from collect import HERE,get_photo,read
from finalize import PRIVACY_CROPS,sha
from tabletop import loader

def restore():
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        for item,src in zip(read(HERE/"inputs.json"),read(HERE/"sources.json"),strict=True):
            dest=HERE/item["image"]
            dest.parent.mkdir(exist_ok=True)
            if dest.exists():
                assert sha(dest)==item["sha256"]
                continue
            scratch=Path(temp)/"frame.jpg"
            scratch.unlink(missing_ok=True)
            if src.get("source_type")=="robot_video":
                name=src["artist"]+"/"+src["title"]
                receipt=loader.source((src["id"],name),known=src,dest=scratch)
                assert receipt["first_video_bytes_sha256"]==src["first_video_bytes_sha256"]
                if src["id"] in PRIVACY_CROPS:
                    with Image.open(scratch) as photo:
                        view=photo.crop(PRIVACY_CROPS[src["id"]])
                    view.save(scratch,"JPEG",quality=93,subsampling=0)
            else:
                if not get_photo(src,scratch,item["sha256"]):raise OSError("Source rendition changed")
            assert sha(scratch)==item["sha256"]
            dest.write_bytes(scratch.read_bytes())

if __name__=="__main__":
    restore()
