"""Acquire preselected MAD-Real categories without downloading the full 2.19GB ZIP.

Uses the existing range-reader implementation read-only; all output stays in v2.
"""
import hashlib
import importlib.util
import json
import struct
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("mad_v1_range_reader", ROOT.parent / "lego_mad" / "download_subset.py")
SOURCE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SOURCE)
CATEGORIES = ("Elephant", "Parrot", "Pig")
WEIGHT_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"


def main():
    remote = SOURCE.RemoteZipReader(SOURCE.URL)
    with zipfile.ZipFile(remote) as archive:
        members = [m for m in archive.infolist() if not m.is_dir() and any(c in m.filename.split("/") for c in CATEGORIES)]
    total = sum(m.file_size for m in members)
    if total > 850_000_000: raise RuntimeError("Dataset cap exceeded")
    base = (ROOT / "real").resolve(); base.mkdir(exist_ok=True)
    def fetch(info):
        destination = (base / info.filename).resolve()
        if not destination.is_relative_to(base): raise RuntimeError("Unsafe archive path")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            start = info.header_offset
            end = min(remote.length - 1, start + 30 + len(info.filename.encode()) + len(info.extra) + info.compress_size + 65536)
            for attempt in range(4):
                try:
                    req = urllib.request.Request(SOURCE.URL, headers={"Range": f"bytes={start}-{end}"})
                    with urllib.request.urlopen(req, timeout=120) as response:
                        if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
                            raise RuntimeError("Incorrect range response")
                        chunk = response.read(end - start + 1)
                    if chunk[:4] != b"PK\x03\x04": raise RuntimeError("Invalid ZIP member")
                    name_size, extra_size = struct.unpack_from("<HH", chunk, 26)
                    offset = 30 + name_size + extra_size
                    packed = chunk[offset:offset + info.compress_size]
                    data = packed if info.compress_type == 0 else zlib.decompress(packed, -15) if info.compress_type == 8 else None
                    if data is None or len(data) != info.file_size or zlib.crc32(data) & 0xffffffff != info.CRC:
                        raise RuntimeError("Invalid ZIP member length/CRC")
                    destination.write_bytes(data)
                    break
                except Exception:
                    if attempt == 3: raise
                    time.sleep(attempt + 1)
        data = destination.read_bytes()
        if len(data) != info.file_size or zlib.crc32(data) & 0xffffffff != info.CRC: raise RuntimeError("Existing member mismatch")
        return {"path": str(destination.relative_to(ROOT)), "zip_member": info.filename, "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(), "source_domain": "real_capture"}
    records = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for job in as_completed([pool.submit(fetch, member) for member in members]):
            records.append(job.result()); print(f"download {len(records)}/{len(members)} {records[-1]['zip_member']}", flush=True)
    report = {"url": SOURCE.URL, "license": "CC-BY-NC-SA-4.0", "categories": CATEGORIES, "raw_bytes": total,
              "compressed_bytes": sum(m.compress_size for m in members), "records": sorted(records, key=lambda r: r['path'])}
    (ROOT / "acquisition.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    weights = ROOT / "weights"; weights.mkdir(exist_ok=True)
    target = weights / "resnet18-f37072fd.pth"
    if not target.exists():
        with urllib.request.urlopen(WEIGHT_URL, timeout=120) as response:
            data = response.read(60_000_001)
        if len(data) > 60_000_000: raise RuntimeError("Weight download cap exceeded")
        if not hashlib.sha256(data).hexdigest().startswith("f37072fd"): raise RuntimeError("Official weight checksum prefix mismatch")
        target.write_bytes(data)
    checksum = hashlib.sha256(target.read_bytes()).hexdigest()
    if not checksum.startswith("f37072fd"): raise RuntimeError("Existing weight checksum mismatch")
    (ROOT / "weights" / "provenance.json").write_text(json.dumps({"url": WEIGHT_URL, "sha256": checksum,
        "model": "torchvision ResNet18 IMAGENET1K_V1", "bytes": target.stat().st_size}, indent=2), encoding="utf-8")
    print("Acquisition complete; all members CRC/SHA checked.", flush=True)


if __name__ == "__main__": main()
