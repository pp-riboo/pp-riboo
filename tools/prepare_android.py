"""Prepare a project-local Android toolchain without changing global SDKs/prefs.

Run with the project's Python: .venv/Scripts/python.exe tools/prepare_android.py
All writes are constrained to this script's sibling android/ directory. Existing
SDK folders are read-only copy sources. Downloads stay cached with provenance.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent / "android"
DOWNLOADS = ROOT / "downloads"
SOURCE_SDK = Path(r"C:\Android\Sdk")
API = "https://api.adoptium.net/v3/assets/latest/17/hotspot?architecture=x64&image_type=jdk&os=windows&vendor=eclipse"
NDK_URL = "https://dl.google.com/android/repository/android-ndk-r27c-windows.zip"
NDK_SHA1 = "ac5f7762764b1f15341094e148ad4f847d050c38"
NDK_SIZE = 781511249
NDK_SOURCE = "https://github.com/android/ndk/wiki/Home/24fe2d7ee3591346e0e8ae615977a15c0a4fba40"


def local(path: Path):
    resolved = path.resolve()
    if not resolved.is_relative_to(ROOT.resolve()):
        raise ValueError(f"Destination is outside project toolchain: {resolved}")
    return resolved


def write_json(path, payload):
    local(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def urlopen(url, timeout=120):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Yaneodo-Toolchain-Setup/1.0"}), timeout=timeout)


def download(url, filename, checksum, algorithm, size):
    target = local(DOWNLOADS / filename)
    if target.exists() and target.stat().st_size == size and digest(target, algorithm) == checksum:
        print(f"Cached verified: {filename}", flush=True)
        return target
    partial = local(target.with_suffix(target.suffix + ".partial"))
    last_error = None
    for attempt in range(3):
        try:
            with urlopen(url) as response, partial.open("wb") as output:
                total = 0
                report_at = 64 * 1024 * 1024
                while chunk := response.read(4 * 1024 * 1024):
                    total += len(chunk)
                    if total > size:
                        raise ValueError(f"Download larger than official size: {filename}")
                    output.write(chunk)
                    if total >= report_at:
                        print(f"Downloading {filename}: {total / 1024 / 1024:.0f}/{size / 1024 / 1024:.0f} MiB", flush=True)
                        report_at += 64 * 1024 * 1024
            if partial.stat().st_size != size or digest(partial, algorithm) != checksum:
                raise ValueError(f"Official {algorithm} or size mismatch: {filename}")
            partial.replace(target)
            print(f"Verified {algorithm}: {filename} {checksum}", flush=True)
            return target
        except Exception as exc:
            last_error = exc
            print(f"Download attempt {attempt + 1} failed for {filename}: {exc}", flush=True)
            if attempt != 2:
                time.sleep(2)
    raise RuntimeError(f"Cannot obtain verified archive: {filename}") from last_error


def extract_verified(archive, destination):
    destination = local(destination)
    marker = local(destination / ".complete.json")
    archive_sha = digest(archive)
    if marker.exists() and json.loads(marker.read_text(encoding="utf-8")).get("sha256") == archive_sha:
        print(f"Already extracted: {destination}", flush=True)
        return
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zip_file:
        members = zip_file.infolist()
        for entry in members:
            name = entry.filename.replace("\\", "/")
            parts = PurePosixPath(name).parts
            if not parts or name.startswith("/") or ".." in parts or any(":" in part for part in parts):
                raise ValueError(f"Unsafe archive member: {name}")
            if stat.S_ISLNK(entry.external_attr >> 16):
                raise ValueError(f"Symbolic link in archive is not allowed: {name}")
            final = local(destination.joinpath(*parts))
            if not final.is_relative_to(destination):
                raise ValueError(f"Archive path escapes destination: {name}")
        for i, entry in enumerate(members):
            zip_file.extract(entry, destination)
            if i and i % 5000 == 0:
                print(f"Extracting {archive.name}: {i}/{len(members)} entries", flush=True)
    write_json(marker, {"archive": archive.name, "sha256": archive_sha, "entries": len(members)})
    print(f"Extracted: {destination}", flush=True)


def copy_sdk():
    sdk = local(ROOT / "sdk")
    sdk.mkdir(parents=True, exist_ok=True)
    selections = ["platforms/android-36", "build-tools/36.0.0", "platform-tools", "cmdline-tools/latest", "cmake/3.22.1", "licenses"]
    records = []
    for selection in selections:
        source = (SOURCE_SDK / selection).resolve()
        if not source.is_relative_to(SOURCE_SDK.resolve()) or not source.is_dir():
            raise ValueError(f"SDK source unavailable: {source}")
        target = local(sdk / selection)
        target.mkdir(parents=True, exist_ok=True)
        count, byte_count = 0, 0
        for file in source.rglob("*"):
            if file.is_symlink():
                raise ValueError(f"SDK source symlink requires explicit review: {file}")
            if file.is_file():
                dest = local(target / file.relative_to(source))
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists() or digest(file) != digest(dest):
                    shutil.copy2(file, dest)
                if digest(file) != digest(dest):
                    raise ValueError(f"SDK copy checksum mismatch: {file}")
                count += 1
                byte_count += file.stat().st_size
        records.append({"source": str(source), "destination": str(target), "file_count": count, "bytes": byte_count})
        print(f"Copied and SHA256 verified SDK source: {selection} ({count} files)", flush=True)
    return sdk, records


def main():
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    release_file = local(DOWNLOADS / "adoptium-release.json")
    if release_file.exists():
        release = json.loads(release_file.read_text(encoding="utf-8"))
    else:
        with urlopen(API) as response:
            release = json.load(response)[0]
        if release["version"]["major"] != 17:
            raise ValueError("Official API did not return JDK 17")
        write_json(release_file, release)
    package = release["binary"]["package"]
    with ThreadPoolExecutor(max_workers=3) as pool:
        jdk_job = pool.submit(download, package["link"], package["name"], package["checksum"], "sha256", package["size"])
        ndk_job = pool.submit(download, NDK_URL, "android-ndk-r27c-windows.zip", NDK_SHA1, "sha1", NDK_SIZE)
        sdk_job = pool.submit(copy_sdk)
        jdk_archive = jdk_job.result()
        ndk_archive = ndk_job.result()
        sdk, sdk_copies = sdk_job.result()
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(extract_verified, jdk_archive, ROOT / "jdk"),
                pool.submit(extract_verified, ndk_archive, ROOT / "ndk")]
        for job in jobs:
            job.result()
    jdk_roots = list((ROOT / "jdk").glob("*/bin/java.exe"))
    if len(jdk_roots) != 1:
        raise ValueError("Expected exactly one JDK 17 Java executable")
    java_home = jdk_roots[0].parents[1]
    ndk_home = ROOT / "ndk" / "android-ndk-r27c"
    if not (ndk_home / "source.properties").exists():
        raise ValueError("Extracted NDK is incomplete")
    manifest = {
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "JAVA_HOME": str(java_home), "ANDROID_SDK_ROOT": str(sdk), "ANDROID_NDK_ROOT": str(ndk_home),
        "jdk": {"version": release["release_name"], "url": package["link"], "sha256": digest(jdk_archive), "size": jdk_archive.stat().st_size, "metadata_source": API},
        "ndk": {"version": "27.2.12479018", "url": NDK_URL, "sha1": digest(ndk_archive, "sha1"), "sha256": digest(ndk_archive), "size": ndk_archive.stat().st_size, "metadata_source": NDK_SOURCE},
        "sdk_copies": sdk_copies,
        "scope": "Project-local only; no global SDK, environment, or Unity preference writes.",
    }
    write_json(ROOT / "toolchain-manifest.json", manifest)
    write_json(ROOT / "toolchain.json", {"jdk": str(java_home), "sdk": str(sdk), "ndk": str(ndk_home)})
    env_text = "\n".join(f"$env:{key} = '{manifest[key]}'" for key in ("JAVA_HOME", "ANDROID_SDK_ROOT", "ANDROID_NDK_ROOT")) + "\n"
    env_text += f"$env:GRADLE_USER_HOME = '{ROOT / 'gradle-cache'}'\n"
    env_text += f"$env:ANDROID_USER_HOME = '{ROOT / 'android-user'}'\n"
    local(ROOT / "use-toolchain.ps1").write_text(env_text, encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
