"""Range-read the official MAD-Real ZIP. Never treats rendered samples as real.

Data: CC BY-NC-SA 4.0; research use only; see upstream-README.md.
"""
import argparse
import hashlib
import io
import json
import time
import urllib.request
import zipfile
import zlib
import struct
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from pathlib import Path

URL = "https://drive.usercontent.google.com/download?id=146sKbkUUFW7xJTG2LGm_OgXjMX3fDNxN&export=download&confirm=t"
ROOT = Path(__file__).resolve().parent


class RemoteZipReader(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos, self.transferred = url, 0, 0
        request = urllib.request.Request(url, headers={"Range": "bytes=-22"})
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 206:
                raise RuntimeError("Server did not honor Range; refusing full 2GB download")
            self.length = int(response.headers["Content-Range"].split("/")[-1])
            self.tail = response.read()

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.length + offset
        if self.pos < 0: raise ValueError("negative seek")
        return self.pos

    def read(self, size=-1):
        if size < 0: size = self.length - self.pos
        if size == 0 or self.pos >= self.length: return b""
        end = min(self.length - 1, self.pos + size - 1)
        for attempt in range(4):
            try:
                request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
                with urllib.request.urlopen(request, timeout=90) as response:
                    expected = f"bytes {self.pos}-{end}/"
                    if response.status != 206 or not response.headers.get("Content-Range", "").startswith(expected):
                        raise RuntimeError("Incorrect Range response")
                    data = response.read(end - self.pos + 1)
                if len(data) != end - self.pos + 1: raise RuntimeError("truncated range")
                self.pos += len(data); self.transferred += len(data)
                return data
            except Exception:
                if attempt == 3: raise
                time.sleep(1 + attempt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", help="Exact case-sensitive ZIP category, after --list")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    remote = RemoteZipReader(URL)
    with zipfile.ZipFile(remote) as archive:
        listing = [{"name": z.filename, "bytes": z.file_size, "compressed_bytes": z.compress_size, "crc32": z.CRC} for z in archive.infolist()]
        (ROOT / "real-zip-manifest.json").write_text(json.dumps({"url": URL, "zip_bytes": remote.length, "members": listing}, indent=2), encoding="utf-8")
        counts = Counter()
        for item in listing:
            if item["name"].lower().endswith((".png", ".jpg", ".jpeg")):
                counts["/".join(item["name"].split("/")[:-1])] += 1
        print(json.dumps(dict(counts), indent=2), flush=True)
        if args.list or not args.category: return
        members = [z for z in archive.infolist() if not z.is_dir() and args.category in z.filename.split("/")]
        if not members: raise RuntimeError("No matching category")
        total = sum(z.file_size for z in members)
        if total > 650_000_000: raise RuntimeError(f"Subset exceeds 650MB cap: {total}")
        base = (ROOT / "real").resolve(); base.mkdir(parents=True, exist_ok=True)
        def fetch(info):
            destination = (base / info.filename).resolve()
            if not destination.is_relative_to(base): raise RuntimeError("Unsafe ZIP path")
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                # One bounded Range per member instead of ZipFile's three tiny requests.
                start = info.header_offset
                end = min(remote.length - 1, start + 30 + len(info.filename.encode("utf-8")) + len(info.extra) + info.compress_size + 65536)
                req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=120) as response:
                    if response.status != 206: raise RuntimeError("Range was not honored")
                    chunk = response.read(end - start + 1)
                if chunk[:4] != b"PK\x03\x04": raise RuntimeError("Invalid local ZIP header")
                name_size, extra_size = struct.unpack_from("<HH", chunk, 26)
                offset = 30 + name_size + extra_size
                packed = chunk[offset:offset + info.compress_size]
                data = packed if info.compress_type == 0 else zlib.decompress(packed, -15) if info.compress_type == 8 else None
                if data is None or zlib.crc32(data) & 0xffffffff != info.CRC: raise RuntimeError("ZIP CRC mismatch")
                destination.write_bytes(data)
            data = destination.read_bytes()
            if len(data) != info.file_size or zlib.crc32(data) & 0xffffffff != info.CRC: raise RuntimeError("Existing member mismatch")
            return {"zip_member": info.filename, "path": str(destination.relative_to(ROOT)), "sha256": hashlib.sha256(data).hexdigest(), "source_domain": "real_capture"}
        records = []
        with ThreadPoolExecutor(max_workers=6) as pool:
            jobs = {pool.submit(fetch, info): info for info in members}
            for job in as_completed(jobs):
                record = job.result(); records.append(record)
                print(f"{len(records)}/{len(members)} {record['zip_member']}", flush=True)
        records.sort(key=lambda x: x['zip_member'])
        (ROOT / f"subset-{args.category}.json").write_text(json.dumps({"source_url": URL, "license": "CC-BY-NC-SA-4.0", "scope": "research_candidate_not_production_selection", "records": records, "index_range_bytes_downloaded": remote.transferred, "selected_uncompressed_bytes": total, "selected_compressed_bytes": sum(z.compress_size for z in members)}, indent=2), encoding="utf-8")


if __name__ == "__main__": main()
