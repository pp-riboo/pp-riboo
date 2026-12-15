"""Bounded local pipe to the project's software z-buffer. Python image arrays use RGB."""
import argparse
import atexit
import os
from pathlib import Path
import struct
import subprocess

import numpy as np

ROOT=Path(__file__).resolve().parent
WORKER=ROOT/"DepthRaster.exe"
process=None

def build():
    csc=Path(os.environ["WINDIR"])/"Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run([str(csc),"/nologo","/optimize+","/out:"+str(WORKER),str(ROOT/"DepthRaster.cs")],check=True)

def stop():
    if process is not None:
        process.stdin.close()
        process.wait(timeout=10)

atexit.register(stop)

def render(size,xy,z,rgb,bg):
    global process
    if process is None:
        process=subprocess.Popen([str(WORKER)],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    xyz=np.concatenate((xy,z[:,:,None]),axis=2).astype("<f4")
    colors=np.ascontiguousarray(rgb,dtype=np.uint8)
    count=len(xyz)
    assert xyz.shape==(count,3,3) and colors.shape==(count,3) and count
    background=np.broadcast_to(bg,(3,)).astype("uint8")
    process.stdin.write(struct.pack("<ii",size,count)+background.tobytes()+xyz.tobytes()+colors.tobytes())
    process.stdin.flush()
    pixels=process.stdout.read(size*size*3)
    if len(pixels)!=size*size*3:raise IOError("Depth renderer ended early")
    return np.frombuffer(pixels,dtype=np.uint8).reshape(size,size,3)

def check():
    xy=np.array([[[2,2],[58,2],[2,58]]]*2)
    z=np.array([[0.,0.,0.],[-1.,1.,-1.]])
    inks=np.array([[234,2,12],[7,191,42]])
    a=render(64,xy,z,inks,250)
    b=render(64,xy[::-1],z[::-1],inks[::-1],250)
    assert np.array_equal(a[8,5],inks[0]) and np.array_equal(a[5,46],inks[1])
    assert np.array_equal(a[8,5],b[8,5]) and np.array_equal(a[5,46],b[5,46])
    assert np.all(a[60,60]==250)
    print("Validated intersecting surfaces, reverse draw order and background.")

if __name__=="__main__":
    build()
    check()
