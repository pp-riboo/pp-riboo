"""Inspect the built project APK without installing or modifying a device."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import zipfile
import argparse

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--apk', type=Path, default=ROOT / 'unity/Builds/yaneodo-dev.apk')
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/apk-verification.json')
    args = parser.parse_args()
    apk = args.apk.resolve()
    output = args.output.resolve()
    if not apk.is_relative_to(ROOT) or not output.is_relative_to(ROOT):
        raise ValueError('APK and verification output must stay inside this project')
    toolchain = json.loads((ROOT / "tools/android/toolchain.json").read_text())
    build_tools = Path(toolchain["sdk"]) / "build-tools/36.0.0"
    badging = subprocess.run([str(build_tools / "aapt2.exe"), "dump", "badging", str(apk)],
                             check=True, capture_output=True, text=True, encoding="utf-8").stdout
    signature = subprocess.run([str(Path(toolchain["jdk"]) / "bin/java.exe"), "-jar",
                                 str(build_tools / "lib/apksigner.jar"), "verify", "--verbose", str(apk)],
                                check=True, capture_output=True, text=True, encoding="utf-8").stdout
    with zipfile.ZipFile(apk) as archive:
        assert archive.testzip() is None
        natives = [name for name in archive.namelist() if name.startswith("lib/") and name.endswith(".so")]
    def match(pattern):
        found = re.search(pattern, badging)
        if not found:
            raise RuntimeError("Missing APK field: " + pattern)
        return found.group(1)
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "apk": str(apk.relative_to(ROOT)).replace("\\", "/"), "byte_count": apk.stat().st_size,
              "sha256": sha256(apk.read_bytes()).hexdigest(), "package": match(r"package: name='([^']+)'"),
              "version": match(r"versionName='([^']+)'"), "min_sdk": int(match(r"(?:minSdkVersion|sdkVersion):'(\d+)'")),
              "target_sdk": int(match(r"targetSdkVersion:'(\d+)'")), "abi": match(r"native-code: '([^']+)'"),
              "arcore_required": "uses-feature: name='android.hardware.camera.ar'" in badging,
              "depth_required": "uses-feature: name='com.google.ar.core.depth'" in badging,
              "camera_permission": "android.permission.CAMERA" in badging,
              "internet_permission": "android.permission.INTERNET" in badging,
              "signature_v2_verified": "Verified using v2 scheme (APK Signature Scheme v2): true" in signature,
              "zip_integrity_verified": True, "native_libraries": natives, "physical_device_test": "not_run"}
    assert report["signature_v2_verified"] and report["arcore_required"] and not report["depth_required"]
    assert report["camera_permission"] and report["internet_permission"]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
