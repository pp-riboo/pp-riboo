"""Build the private rehearsal plug-in from a local reviewed descriptor pack and the OpenCV Android AAR."""
import argparse
import hashlib
import shutil
import struct
import subprocess
import zipfile
from pathlib import Path

import numpy as np

AAR_SHA256 = "f71846a313388d9da667a59be1e921669fcf792d1ba264b3898253ca789bc3f0"
SITES = [(11,"n040"),(11,"n043"),(40,"n094"),(40,"n095"),(40,"s40-c1-v1"),(40,"s40-c1-v2")]

def build(aar, anchors, ndk, output):
    output.mkdir(parents=True, exist_ok=True)
    if hashlib.sha256(aar.read_bytes()).hexdigest() != AAR_SHA256:
        raise ValueError("Expected org.opencv:opencv:4.12.0")
    with zipfile.ZipFile(aar) as z:
        for name in z.namelist():
            if name.startswith("prefab/modules/opencv_java4/include/"):
                z.extract(name, output)
        for name in ("libc++_shared.so", "libopencv_java4.so"):
            with z.open("jni/arm64-v8a/"+name) as src, (output/name).open("wb") as dst:
                shutil.copyfileobj(src,dst)
    with np.load(anchors,allow_pickle=False) as arrays, (output/"anchors.bin").open("wb") as dest:
        dest.write(struct.pack("<i",len(SITES)))
        for step,key in SITES:
            site,points,desc,shape=(arrays[key+"_"+field] for field in ("site","points","descriptors","shape"))
            if desc.shape!=(len(points),128) or not np.array_equal(desc,desc.astype(np.uint8)):
                raise ValueError("Unexpected SIFT descriptor encoding")
            dest.write(struct.pack("<5i",step,*shape,len(site),len(points)))
            dest.write(site.astype("<f4").tobytes())
            dest.write(points.astype("<f4").tobytes())
            dest.write(desc.astype(np.uint8).tobytes())
    asm=output/"bank.S"
    asm.write_text('.section .rodata\n.balign 8\n.global riboo_anchors\n.hidden riboo_anchors\nriboo_anchors:\n.incbin "anchors.bin"\n.section .note.GNU-stack,"",%progbits\n',encoding="ascii")
    clang=ndk/"toolchains/llvm/prebuilt/windows-x86_64/bin/clang++.exe"
    subprocess.run([str(clang),"--target=aarch64-linux-android26","-std=c++17","-O2","-fPIC","-fvisibility=hidden",
                    "-shared","-s","-Wl,-z,max-page-size=16384","-Wl,-soname,libriboo_site.so","-Iprefab/modules/opencv_java4/include",
                    str(Path(__file__).with_name("reviewed_site.cpp").resolve()),asm.name,"-L.","-lopencv_java4","-o","libriboo_site.so"],
                   cwd=output,check=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("aar","anchors","ndk","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    build(**vars(parser.parse_args()))
