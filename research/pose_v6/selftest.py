"""Known synthetic camera transform tests only; never labeled training errors."""
from geometry import *
def main():
    setup();out=ROOT/'alignment-selftest.json';p=R/'lego_mad/real/MAD-Real/Bird/train/good/21.jpg';a,_=rgb(p)
    matrix=cv2.getRotationMatrix2D((SIZE/2,SIZE/2),5,1.02);matrix[:,2]+=[4,-3]
    moved=cv2.warpAffine(a,matrix,(SIZE,SIZE));estimated=align(descriptor(moved),descriptor(a));assert estimated['success']
    points=np.array([[100,100],[280,100],[100,280],[280,280]],float);error=float(np.linalg.norm(points@matrix[:,:2].T+matrix[:,2]-(points@np.array(estimated['matrix'])[:,:2].T+np.array(estimated['matrix'])[:,2]),axis=1).mean());assert error<2
    blank=descriptor(np.zeros_like(a));assert not align(blank,blank)['success']
    dump(out,{'passed':True,'known_transform_mean_error_px':error,'blank_image_rejected':True,'training_error_images_created':0,'scope':'one fit-normal image with known synthetic camera change, not proof on real 3D scenes'});print(read(out))
if __name__=='__main__':main()
