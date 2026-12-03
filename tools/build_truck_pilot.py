"""Build the truck photo pilot with the project's Android toolchain in a separate APK."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part-manual", action="store_true", help="Build the part-to-manual edition into its own directory.")
    edition = "truck31146-part-manual" if parser.parse_args().part_manual else "truck31146-pilot"
    out = ROOT / "unity/Builds" / edition
    scratch = ROOT / "tmp" / (edition + "-build")
    editor = Path(os.environ.get("UNITY_EXE", "Unity.exe"))
    tool = json.loads((ROOT/"tools/android/toolchain.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    temp_dir = scratch/"temp"
    temp_dir.mkdir(exist_ok=True)
    log = scratch/"build.log"
    env = dict(os.environ, JAVA_HOME=tool["jdk"], ANDROID_SDK_ROOT=tool["sdk"],
               ANDROID_NDK_ROOT=tool["ndk"], GRADLE_USER_HOME=str(ROOT/"tools/android/gradle-cache"),
               ANDROID_USER_HOME=str(ROOT/"tools/android/android-user"), YANEODO_BUILD_OUTPUT=str(out),
               TEMP=str(temp_dir), TMP=str(temp_dir))
    args = [str(editor), "-batchmode", "-nographics", "-quit", "-projectPath", str(ROOT/"unity"),
            "-buildTarget", "Android", "-executeMethod", "Yaneodo.Editor.BuildTools.BuildEmulator",
            "-logFile", str(log)]
    status = subprocess.run(args, cwd=ROOT/"unity", env=env, creationflags=subprocess.CREATE_NO_WINDOW).returncode
    # Keep compiler diagnostics but redact user profile paths and machine IDs from this scratch log.
    import re
    if log.exists():
        contents = log.read_text(encoding="utf-8", errors="replace")
        contents = re.sub(r"(?i)[A-Z]:[\\/]+Users[\\/]+[^\\/\s\x22]+", "<profile>", contents)
        for key in ("COMPUTERNAME", "USERNAME"):
            value = os.environ.get(key, "")
            if len(value) >= 2:
                contents = contents.replace(value, "<local>")
        contents = re.sub(r"(?im)^(.*(?:access token|serial number|entitlementgroup|machine id|correlation id).*)$", "[local licensing detail]", contents)
        log.write_text(contents, encoding="utf-8")
    apk = out/"yaneodo-dev.apk"
    if status or not apk.is_file() or not log.exists() or "YANEODO_APK_BUILT:" not in contents:
        print("Android build did not complete; inspect the project scratch log.")
        return status or 1
    with apk.open("rb") as f:
        print("APK", apk.relative_to(ROOT).as_posix(), "SHA256", hashlib.file_digest(f,"sha256").hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
