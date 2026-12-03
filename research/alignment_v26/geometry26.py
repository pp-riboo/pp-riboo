from utils26 import *
import geometry25
from render26 import render_without_cycles as render
from geometry25 import normalized_mesh,crop
from geometry21 import ref_camera,smooth

def template(m,t):
 rot,pos,K=ref_camera(t)
 im,mask,_=render(m,rot,pos,K)
 _,_,A=crop(im,mask,.5)
 # Rerasterization preserves the exact pixel-to-world relationship after crop.
 im,mask,xyz=render(m,rot,pos,A@K)
 return smooth(im,mask),mask,xyz,A@K

def install():
 geometry25.render=render;geometry25.install()
 import geometry21,pipeline21
 geometry21.template=template;pipeline21.template=template
