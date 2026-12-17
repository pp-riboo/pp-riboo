"""Independent 31146 tractor and trailer reconstruction from booklet 6497655. +X points toward cab nose."""
from layout23 import *
def cab23(m):
    p=m.add
    # Plate, lower stiffener and three axle carriers. The six wheels at 41 rotate around z.
    p(1,4304,0,0,0,-90)
    p(2,91988,-7.5,0,0)
    p(3,2445,-7.5,1,0)
    p(4,67687,-.5,-1,0,90)
    p(4,3023,-2,-1,0,90)
    for s in (-1,1):p(5,33909,-3.5,-1,s,180 if s>0 else 0)
    p(5,3023,-5,-1,0,90)
    for s in (-1,1):
        p(6,28802,-6.5,-1,s*.5,0 if s<0 else 180)
        p(6,3710,-130,2,32*s,X23(-s*90),units='ldu')
        p(6,79756,-130,2,32*s,X23(-s*90),units='ldu')
    p(7,3022,-8.5,-1,0)
    for x in (-13.5,-10.5):p(7,67687,x,-1,0,90)
    p(7,3023,-12,-1,0,90)
    for s in (-1,1):p(8,98282,-.5,-4,s,0 if s<0 else 180)
    p(9,11215,-2,-5,0,90)
    p(10,3795,-11.5,-2,0)
    p(10,3031,-6.5,-2,0)
    p(11,3832,-8.5,-3,0)
    p(11,27263,-3,-3,-1.5,-90)
    p(11,27263,-3,-3,1.5,180)
    for s in (-1,1):p(12,93273,-.5,-3,1.5*s,90)
    for s in (-1,1):p(13,26604,0,-8,.5*s,0 if s<0 else -90)
    for s in (-1,1):p(14,87087,-1,-8,.5*s,0 if s<0 else 180)
    for s in (-1,1):
        for h in (-6,-7):p(15,35480,-2,h,s,90)
        p(15,6141,-2,-8,1.5*s)
    p(16,4871,-3.5,-6,0)
    for s in (-1,1):p(16,3023,-3.5,-7,s*1.5)
    p(17,3021,-6,-4,0)
    p(17,49153,-11.5,-4,0)
    p(17,15068,-13.5,-2,0,90)
    for s in (-1,1):
        p(18,6541,-5,-5,s*1.5)
        p(18,3024,-5,-6,s*1.5)
        p(18,60897,-5,-7,s*1.5,0 if s<0 else 180)
    p(19,3023,-2,-8,0,90)
    for s in (-1,1):p(19,32028,-6.5,-3,s*1.5,0 if s<0 else 180)
    # Windscreen and roof lights are a separate unit until step 27.
    def glass(i,*args):return p(i,*args,group='glass',join=27)
    glass(20,3710,-3,-8,0,90)
    for z in (-1,1):glass(21,6223,-3.5,-11,z)
    glass(22,3020,-4.5,-8,0,90)
    glass(23,2431,-3,-12,0,90)
    for z in (-1.5,1.5):glass(23,'3070b',-4,-12,z)
    glass(24,3010,-5,-11,0,90)
    for s in (-1,1):
        glass(25,3024,-5,-12,1.5*s)
        glass(25,15573,-4.5,-12,.5*s)
    for s in (-1,1):
        glass(26,32828,-5,-13,1.5*s)
        glass(26,32828,-4.5,-13,.5*s)
    for x in (-7,-6):p(28,87544,x,-13,0,90)
    for j,s in [(29,1),(30,-1)]:
        for y in (-8,-13):p(j,22885,-6.5,y,1.5*s,180 if s>0 else 0)
        side=xyz23([0,s,0],[0,0,-s],[-1,0,0])
        for y in (-44,-84):p(j,3023,-140,y,s*48,side,units='ldu')
        p(j,11477,-130,-34,s*40,side,units='ldu')
        p(j,'3069b',-140,-64,s*56,side,units='ldu')
        p(j,25269,-140,-94,s*56,side@Y23(90 if s>0 else 0),units='ldu')
        p(j,54200,-120,-54,s*40,side,units='ldu')
        p(j,85984,-120,-84,s*40,side,units='ldu')
    p(31,88930,-6.5,-13,0,90)
    for s in (-1,1):p(32,54200,-5,-13,1.5*s,-90)
    p(32,85984,-4.5,-13,0,-90)
    for s in (-1,1):p(33,65571,-100,-30,s*30,0 if s>0 else 180,units='ldu',note='Check the pin shoulder and vertical clip fit.')
    # Front grille and bumper are held in front of the 4304 and the pair of 26604 side studs.
    f=xyz23([0,-1,0],[-1,0,0],[0,0,-1])
    def front(j,*args):return p(j,*args,units='ldu',join=39,group='grille')
    front(34,3020,18,-24,0,f)
    front(34,3023,26,-54,0,f@Y23(90))
    for s in (-1,1):front(35,2420,26,-14,10*s,f@Y23(0 if s<0 else 90))
    for y in (-14,-34,-54):front(36,'2412b',34,y,0,f@Y23(90))
    for s in (-1,1):
        front(37,3024,34,-14,30*s,f)
        front(37,6141,42,-14,30*s,f)
    front(38,78329,34,6,0,f@Y23(90))
    for s in (-1,1):front(38,'3069b',42,6,30*s,f@Y23(90))
    front(38,'3070b',42,6,0,f)
    # The four hollow studs fit the four centre posts under the odd-width bumper on p26.
    for s in (-1,1):front(38,35480,26,6,20*s,f@Y23(90))
    for s in (-1,1):p(40,63864,0,-54,28*s,X23(-s*90),units='ldu')
    p(40,87079,-.5,-9,0)
    for x in (-270,-210,-10):
        for s in (-1,1):
            for k in (11209,11208):p(41,k,x,-3,34.5*s,180 if s>0 else 0,units='ldu',note='Wheel centered on visual proxy. Verify axial fit and orientation.')
    return m.confirm(41)
def trailer23(m):
    # Trailer longitudinal coordinate u starts at the kingpin axis and increases toward the tail.
    def a(n,k,u,h,z,r=0,units=False,**kwargs):
        what='bogie'if n<46 else 'deck'if n<51 else'trailer'
        join=51 if n<51 else n
        if units:m.add(n,k,-230-u,h,z,r,units='ldu',group=what,join=join,**kwargs)
        else:m.add(n,k,-11.5-u,h,z,r,group=what,join=join,**kwargs)
    a(42,3795,13,-1,0)
    for u in (13,15):a(43,67687,u,0,0,90)
    a(44,28802,15.5,-2,0,90)
    for s in (-1,1):a(44,'3070b',332,-6,30*s,Z23(-90),True)
    a(44,'2412b',332,-6,0,xyz23([0,0,1],[1,0,0],[0,1,0]),True)
    a(45,3021,13.5,-2,0)
    for s in (-1,1):a(45,99780,11,-2,.5*s,0 if s<0 else 180)
    a(46,2445,10,-3,0)
    a(47,3021,5.5,-4,0)
    a(48,3023,4.5,-2,0,90)
    for s in (-1,1):a(48,99780,6,-2,.5*s,0 if s<0 else 180)
    for s in (-1,1):a(49,60897,14.5,-4,.5*s,0 if s<0 else 180)
    a(49,15068,15,-3,0,90)
    a(50,3738,3,-5,0)
    a(50,15535,0,-6,0)
    for u in (3.5,6.5):a(52,35480,u,-6,0,90)
    for s in (-1,1):a(52,99781,5,-6,.5*s,0 if s<0 else 180)
    for s in (-1,1):
        # The two plates are quarter-turned, so each chamfer faces the lower front corner.
        mat=xyz23([s,0,0],[0,0,-s],[0,1,0])
        a(53,26601,100,-28,32*s,mat@Y23(-90 if s>0 else 180),True)
    for s in (-1,1):
        mat=xyz23([0,-s,0],[0,0,-s],[1,0,0])
        a(54,78329,170,-18,32*s,X23(-90*s),True)
        a(54,63864,170,-18,40*s,X23(-90*s),True)
        a(54,11477,220,-18,24*s,mat,True)
    for s in (-1,1):
        mat=xyz23([s,0,0],[0,0,-s],[0,1,0])
        a(55,27263,110,-18,40*s,mat@Y23(180 if s>0 else 90),True)
    a(56,3001,9,-6,0)
    for s in (-1,1):
        rot=X23(-90*s)
        a(57,23443,290,-28,s*30,rot,True,note='Check foldable light angle and barrel orientation.')
        a(57,58176,290,-28,s*51,rot,True,note='Check barrel insertion depth.')
    a(58,2419,9.5,-7,0,90)
    for s in (-1,1):a(58,32000,10,-10,.5*s)
    a(58,47457,10.5,-12,0,-90)
    a(59,3795,7,-7,0,90)
    for s in (-1,1):
        a(59,41682,7,-8,s,0 if s<0 else 180)
        a(59,32028,140,-74,32*s,xyz23([s,0,0],[0,0,-s],[0,1,0]),True)
    a(60,2419,4.5,-7,0,-90)
    for s in (-1,1):
        for u in (6,8):a(61,'3069b',u,-8,2.5*s)
    for u in (13,15):
        for s in (-1,1):
            for k in (50951,93593):a(62,k,u*20,5,30*s,180 if s>0 else 0,True,note='Verify wheel placement on proxy holder.')
    return m.confirm(63)
def truck23():
    return trailer23(cab23(Model23('truck')))
if __name__=='__main__':
    from contacts23 import print23
    m=truck23()
    print23(m.all)
