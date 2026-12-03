"""Use the same pixel centers for foreground validity and 3D surface lookup."""
from utils26 import *

def grid_features(f,mask,limit=1200):
 h,w=f.shape[-2:];yy,xx=np.mgrid[:h,:w];xy=np.stack([xx,yy],-1).astype('float32')*223/(w-1);pixel=np.rint(xy).astype(int)
 assert mask.shape==(224,224)
 valid=mask[pixel[:,:,1],pixel[:,:,0]]>0;yy,xx=np.where(valid)
 if len(xx)>limit:ids=np.linspace(0,len(xx)-1,limit).astype(int);yy=yy[ids];xx=xx[ids]
 return f[:,yy,xx].T,xy[yy,xx]

def install():
 import pipeline21,pipeline22
 pipeline21.grid_features=grid_features;pipeline22.grid_features=grid_features
