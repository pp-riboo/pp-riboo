"""Sparse human-readable multi-view labels, inferred from the colored surfaces. Missing labels mean UNKNOWN.
Coordinates in each reconstructed lattice: x,z from zero in studs, y up from zero in plates.
A matching external shape is a design-family surrogate. It does not prove the mold or the element number.
"""
from grid24 import *
from omrshape10 import local
CATALOG24={
  3:{(1,1):3005,(1,2):3004,(1,3):3622,(1,4):3010,(1,6):3009,(1,8):3008,
     (2,2):3003,(2,3):3002,(2,4):3001,(2,6):2456,(2,8):3007,(2,10):3006},
  1:{(1,1):3024,(1,2):3023,(1,3):3623,(1,4):3710,(1,6):3666,(1,8):3460,
     (2,2):3022,(2,3):3021,(2,4):3020,(2,6):3795,(2,8):3034,(2,12):2445,(2,16):4282,
     (4,4):3031,(4,6):3032,(4,8):3035,(4,10):3030,(4,12):3029,(6,6):3958,(6,8):3036,
     (6,10):3033,(6,12):3028,(6,16):3027,(6,24):3026,(8,8):41539,(8,16):92438}}
class Labels24:
    def __init__(self,n):
        self.n=n;self.rows=[]
    def add(self,x,z,y,w,d,num=1,*,h=3,part=None,weak=False,form='box'):
        assert min(x,z,y)>=0 and min(w,d,h,num)>0
        if part is None:
            part=CATALOG24[h][tuple(sorted((w,d)))]
        if part:
            v,t=local(str(part)+'.dat')
            ext=np.ptp(v,axis=0)/[20.,8.,20.]
            assert np.allclose(sorted(ext[[0,2]]),sorted((w,d)),atol=.035),(self.n,part,w,d,ext)
            assert abs(ext[1]-h)<=.54,(self.n,part,h,ext)
        for i in range(num):
            u=(x,y+i*h,z)
            hi=(x+w,y+(i+1)*h,z+d)
            for q in self.rows:
                if min(np.minimum(hi,q['hi'])-np.maximum(u,q['lo']))>0.01:
                    raise ValueError((self.n,q,part,u,hi))
            self.rows.append(dict(lo=list(u),hi=list(hi),design=str(part) if part else None,kind=form,
                        confidence='mask_only'if weak or not part else'geometry',index=len(self.rows)+1))
    def board(self,w,d,**kw):self.add(0,0,0,w,d,h=1,**kw)
    def slope(self,x,z,y,w,d,num,k,h=3,weak=False):self.add(x,z,y,w,d,num,part=k,h=h,form='slope',weak=weak)
    def circle(self,x,z,y,num=1,sz=1,weak=False):
        self.add(x,z,y,sz,sz,num,part='3062b' if sz==1 else 3941,weak=weak,form='round')
    def validate(self):
        assert len(self.rows)>0
        end=np.max(grid24(self.n).xyz,axis=0)
        for q in self.rows:assert min(end-q['hi'])>-.42,(q,end)
        return self.rows
def train_a24(n):
    g=Labels24(n)
    b,r,s=g.add,g.circle,g.slope
    if n=='0013':
        g.board(6,6)
        b(3,3,1,1,3,7)
        b(0,0,1,1,2);b(1,0,1,1,2,weak=True);b(2,0,1,1,2,weak=True)
        b(0,0,4,1,2,h=1);b(2,0,4,2,1,h=1)
        b(4,0,16,1,3,h=1)
        b(5,0,1,1,2);b(5,2,1,1,2)
        b(5,0,8,1,2);b(5,2,8,1,1)
        s(5,3,8,1,3,1,4286)
        b(4,3,10,1,2);b(4,1,13,1,3)
        r(4,5,13);r(4,4,13);r(4,0,13,weak=True);r(4,0,10,weak=True)
    elif n=='0342':
        g.board(6,10)
        b(3,0,20,1,3,5)
        s(1,0,16,2,2,6,3039)
        b(0,0,13,1,2)
        b(0,1,4,1,2)
        b(0,2,13,1,1)
        b(1,2,13,1,1,weak=True);b(2,2,13,1,1,weak=True)
        b(1,0,13,2,1)
        b(4,3,4,2,1);b(4,4,4,2,1);b(4,1,4,2,1)
        b(4,6,4,2,2,part=3941,form='round')
        r(5,9,4)
        s(0,8,1,2,1,1,'4460b',9)
    elif n=='0770':
        b(18,1,5,2,2,7)
        b(17,1,26,3,2)
        s(1,5,4,2,1,3,60481,6)
        s(6,3,4,2,2,4,3660)
        b(6,3,16,4,2)
        b(11,3,4,2,3,2)
        s(14,3,10,3,2,5,3298)
        b(9,0,2,8,1)
        b(1,0,2,3,1,weak=True)
        b(0,5,1,6,1)
        b(4,1,2,3,1,weak=True)
    elif n=='0839':
        b(1,8,1,1,3,5)
        s(7,2,4,2,1,2,'4460b',9)
        b(0,0,1,1,1);b(1,0,1,1,1);b(2,0,1,1,1)
        b(3,0,1,1,1);b(4,0,1,2,1);b(6,0,1,1,1);b(7,0,1,2,1)
        b(0,1,1,6,1);b(0,2,1,2,1);b(2,2,1,2,1)
        b(0,6,1,2,1,h=1);b(2,6,1,2,1,h=1)
        b(6,6,1,2,1,h=1);b(8,5,1,2,2,h=1)
        b(3,5,1,5,1,h=1,part='',weak=True)
        r(2,5,2,2,weak=True)
    elif n=='1336':
        g.board(6,12)
        b(0,8,1,2,2,7)
        b(0,2,1,2,6)
        b(3,3,4,2,2,3)
        s(4,3,13,1,3,3,4286)
        s(1,8,22,2,2,1,3039)
        s(1,3,4,2,1,1,'4460b',9,True);s(2,3,13,2,1,1,'4460b',9,True)
        r(2,0,1,sz=2);r(4,1,1,sz=2)
        b(5,3,1,1,2,weak=True)
        b(2,6,1,4,1,weak=True)
    elif n=='1447':
        r(1,22,1,5)
        s(0,22,16,2,1,1,'3040b')
        s(2,15,16,2,2,1,3039)
        b(4,15,16,2,2)
        s(3,16,4,2,2,4,3043,weak=True)
        b(1,14,4,2,4);b(5,14,4,2,4)
        b(0,1,1,2,6);b(2,2,1,1,4,weak=True);b(3,2,1,1,4,weak=True)
        b(0,0,1,1,1);b(1,0,1,1,1)
        b(2,0,1,2,2);b(4,0,1,1,3);b(5,0,1,1,3)
        b(0,17,1,4,1,weak=True);b(4,17,1,4,1,weak=True)
    else:return None
    return g.validate()
