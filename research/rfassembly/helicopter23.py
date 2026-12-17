"""LL-23. Helicopter transcribed from the main 31146 booklet 6497655, pages 47–65."""
from layout23 import *
def helicopter23():
    m=Model23('helicopter');put=m.add
    # Centre line is z=0. Positive x goes aft. Top of the first plate is y=0.
    put(1,11212,1,0,0)
    put(1,3024,2,-1,0)
    for z in (-1,1):
        put(2,3024,3,0,z)
        put(2,3023,2.5,-1,z)
    put(3,11212,0,-1,0)
    put(4,3623,-1,0,0,90)
    for z in (-1,1):put(5,3024,3,-2,z)
    for x in (-2,1):put(6,11212,x,-2,0)
    # Underside on pages 49 and 50. Each clear spacer is attached to one recessed socket.
    put(7,3024,-2,0,0)
    put(7,3023,-2.5,-1,0)
    put(7,24201,-4,-1,0,90)
    for z in (-1,1):
        put(8,24201,-3,-1,z,90)
        put(8,3024,-2,-1,z)
    put(9,11212,2,-3,0)
    for z in (-1,1):put(10,3623,-1,-3,z)
    put(10,15573,-1.5,-3,0)
    put(10,3024,0,-3,0)
    for z,k in [(-1,29120),(0,11477),(1,29119)]:put(11,k,-3.5,-1,z,90)
    put(12,'4287c',3,-2,0,-90)
    put(13,3024,4,-3,0)
    put(14,3010,2.5,-6,0)
    for z in (-1,1):put(14,3065,1.5,-6,z)
    put(15,3622,0,-6,0,90)
    for z in (-1,0,1):put(16,'3040b',-1,-6,z,90)
    put(17,'3070b',0,-7,0)
    put(17,3710,2.5,-7,0)
    for z in (-1,1):put(17,3623,1,-7,z)
    put(18,3024,3,-8,0)
    for x in (1,2):put(18,34103,x,-8,0,90)
    for z in (-1,0,1):put(19,11477,-.5,-6,z,90)
    # Build on its own until joining the cabin on page 58.
    def tail(j,*args,**kwargs):return put(j,*args,group='tail',join=26,**kwargs)
    tail(20,3460,8.5,-6,0)
    tail(21,3460,8.5,-7,0)
    tail(22,3710,5.5,-8,0)
    tail(22,63864,9,-8,0)
    tail(22,66897,11.5,-8,0,180,note='LDraw tracker part, single pin facing the starboard side.')
    tail(23,54200,7,-8,0,90)
    tail(23,26601,11.5,-9,-.5,90)
    tail(24,'3040b',12,-12,0,90)
    tail(24,54200,12,-12,0,90)
    tail(25,'4287c',5,-5,0,-90)
    # Studs of the SNOT bricks face the tail. Slope bases stand in the vertical plane.
    face=xyz23([0,0,1],[-1,0,0],[0,-1,0])
    for z in (-1,1):
        put(27,32952,3,-8,z,-90)
        put(27,'3040b',94,-54,z*20,face,units='ldu')
        put(27,54200,94,-54,z*20,face,units='ldu')
    put(28,77850,3,-9,0,90)
    put(29,49153,1.5,-9,0)
    put(29,11477,3.5,-8,0,-90)
    # Landing gear. Configurable joint offsets, independent of the photographic verification.
    def landing(*args):return put(30,*args,group='skids',units='ldu',note='Approximate axial insertion and clip articulation. Check on a physical model.')
    landing(2817,20,8,0)
    for a in (-1,1):
        landing('89678',20+20*a,18,0,0 if a>0 else 180)
    for a in (-1,1):
        landing('4697b',20+32*a,18,0,Z23(a*90))
    for s in (-1,1):
        out=45.5*s
        for a in (-1,1):
            mat=xyz23([0,0,-s],[0,-1,0],[-s,0,0])
            landing(98313,20+a*32,35.5,out,mat)
    for s in (-1,1):
        landing(65578,-42,35.5,s*45.5,Z23(90))
        landing(63965,-24,35.5,s*45.5,Z23(90))
    # Rotors are movable. Show a single level rest pose with the blade axis parallel to the fuselage.
    note='Illustrative rotor angle. Axial fit requires a physical check.'
    put(31,67737,1.5,-12.25,0,note=note)
    for x in (-3,6):put(32,4162,x,-13.25,0,note=note)
    put(32,2421,230,-59,18,X23(-90)@Y23(-90),units='ldu',note=note)
    return m.confirm(33)
if __name__=='__main__':
    m=helicopter23()
    a,b,d,_=build23(m.all)
    print('helicopter',len(a),sum(len(q[4])for q in a),'triangles',round(d*1.e3,2),'mm diagonal')
    print('extents in mm',np.ptp(np.vstack([q[3]for q in a]),0)*1000)
