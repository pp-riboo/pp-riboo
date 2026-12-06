"""Build the optional offline 31146 runtime in a private staging directory."""
import argparse
import hashlib
import os
import shutil
import subprocess
from pathlib import Path
import zipfile


def build(aar, opencv, ndk, output):
    digest=hashlib.sha256(aar.read_bytes()).hexdigest()
    if digest!="07a8f71ef890afed8c6087a56220e6d558a492804276ee2dd7cb7f6262242027":
        raise ValueError("Expected Maven com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
    output.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(aar) as archive:
        for name in archive.namelist():
            if name.startswith("headers/") and name.endswith(".h"):
                archive.extract(name,output)
        with archive.open("jni/arm64-v8a/libonnxruntime.so") as src,(output/"libonnxruntime.so").open("wb") as dest:
            shutil.copyfileobj(src,dest)
    clang=ndk/"toolchains/llvm/prebuilt/windows-x86_64/bin/clang++.exe"
    subprocess.run([clang,"--target=aarch64-linux-android26","-std=c++17","-O2","-fPIC","-fvisibility=hidden",
                    "-shared","-s","-Wl,-z,max-page-size=16384","-Wl,-soname,libriboo_parts.so",
                    "-I"+os.path.relpath(opencv/"prefab/modules/opencv_java4/include",output),"-Iheaders",
                    os.path.relpath(Path(__file__).with_name("loose_device.cpp").resolve(),output),
                    "-L"+os.path.relpath(opencv,output),"-L.","-lopencv_java4","-lonnxruntime","-o","libriboo_parts.so"],
                   cwd=output,check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("aar","opencv","ndk","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    build(**{k:v.resolve() for k,v in vars(parser.parse_args()).items()})
