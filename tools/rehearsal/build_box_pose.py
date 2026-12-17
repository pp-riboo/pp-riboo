"""Rebuild the arm64 Android box matcher with the same OpenCV version used for inference."""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile
import hashlib

def build(aar, ndk, output):
    if hashlib.sha256(aar.read_bytes()).hexdigest() != "f71846a313388d9da667a59be1e921669fcf792d1ba264b3898253ca789bc3f0":
        raise ValueError("Expected org.opencv:opencv:4.12.0")
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        folder=Path(temp)
        with zipfile.ZipFile(aar) as archive:
            for name in archive.namelist():
                if name.startswith("prefab/modules/opencv_java4/include/") or name=="jni/arm64-v8a/libopencv_java4.so":
                    archive.extract(name,folder)
        compilers=sorted(ndk.glob("toolchains/llvm/prebuilt/*/bin/clang++"+(".exe" if sys.platform=="win32" else "")))
        subprocess.run([str(compilers[0]),"--target=aarch64-linux-android26","-std=c++17","-O2","-fPIC","-shared","-s",
            "-fvisibility=hidden","-Wl,-z,max-page-size=16384","-Wl,-soname,libriboo_box.so",
            "-Iprefab/modules/opencv_java4/include",str(Path(__file__).with_name("box_pose.cpp").resolve()),
            "-Ljni/arm64-v8a","-lopencv_java4","-o",str(output.resolve())],cwd=folder,check=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("aar","ndk","output"):parser.add_argument("--"+name,required=True,type=Path)
    build(**{k:v.resolve() for k,v in vars(parser.parse_args()).items()})
