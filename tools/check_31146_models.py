"""Identify the validated 31146 preview model set using only the Python standard library."""
import argparse
import hashlib
from pathlib import Path

RESOURCES = Path(__file__).resolve().parents[1] / "unity/Assets/Yaneodo/Resources"
WEIGHTS = {
    "Box31146.bytes": "c65b32c0f852b9eaad6178b68f0aa9fa7d34a89ed61f4516cc5c66217626f316",
    "Box31146Shape.bytes": "7c9eae0f6c02bacf1cc22956cb3897998cd80f324885c543f07a7f7097363ba9",
    "Box31146Layout.bytes": "3860f9eb7273441689bc7a92844aa4bd068f2498c761b064808c98b21cf1baeb",
}
APK = "3e0752c474f68663bad5050b8314a7fbacc09b35be9a9c5299d82517306e9fcf"


def check(path, expected):
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        print(f"MISSING OR UNREADABLE  {path.name}")
        return False
    matches = digest.hexdigest() == expected
    print(f"{'MATCH' if matches else 'DIFFERENT'}  {path.name}")
    return matches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apk", type=Path, help="Optional local rehearsal APK to identify")
    args = parser.parse_args()
    results = [check(RESOURCES / name, digest) for name, digest in WEIGHTS.items()]
    if args.apk is not None:
        results.append(check(args.apk, APK))
    raise SystemExit(0 if all(results) else 1)
