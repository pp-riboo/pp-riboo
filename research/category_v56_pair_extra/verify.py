"""Check published source hashes, real/removed pairs, redactions and camera stability."""
import json
from pathlib import Path
import hashlib
import cv2
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    lock=json.loads((HERE/"frozen.json").read_text("utf-8"))
    for name,expected in lock["files"].items():
        assert digest(HERE/name)==expected
    data=json.loads((HERE/"manifest.json").read_text("utf-8"))["rows"]
    out=[]
    for row in data:
        assert row["split"]=="holdout" and row["scope"]=="whole"
        imgs=[]
        allowed=np.full((180,320),255,np.uint8)
        for x,y,r,b in row["privacy_rectangles"]:
            allowed[y:b,x:r]=0
        for name in ("positive","negative"):
            file=HERE.parent/row[name]
            assert file.resolve().parent==(HERE/"photos").resolve() and digest(file)==row[name+"_sha256"]
            with Image.open(file) as im:
                assert im.mode=="RGB" and im.size==(320,180) and not im.info and not im.getexif()
                arr=np.asarray(im)
            assert (arr[allowed==0]==48).all()
            imgs.append(cv2.cvtColor(arr,cv2.COLOR_RGB2GRAY))
        x,y,r,b=[round(t*(320 if i%2==0 else 180)) for i,t in enumerate(row["bbox"])]
        assert np.all(allowed[y:b,x:r]) and row["bbox"]==row["negative_bbox"]
        corners=cv2.goodFeaturesToTrack(imgs[0],200,.01,5,mask=allowed)
        moved,valid,_=cv2.calcOpticalFlowPyrLK(imgs[0],imgs[1],corners,None)
        displacement=np.linalg.norm((moved-corners).reshape(-1,2),axis=1)
        # Static support in the unredacted scene (incl some robot pixels).
        tracks=displacement[valid.reshape(-1)>0]
        good=valid.reshape(-1)>0
        affine, inliers=cv2.estimateAffinePartial2D(corners[good],moved[good],method=cv2.RANSAC,ransacReprojThreshold=1.6)
        center=np.array([160.,90.])
        shift=np.linalg.norm(affine[:,:2]@center+affine[:,2]-center)
        assert int(inliers.sum())>=40 and shift<2
        out.append(dict(id=row["id"],unmasked_tracks=len(tracks),within_2px=int((tracks<2).sum()),
                        camera_motion_inliers=int(inliers.sum()),center_shift_px=round(float(shift),3),
                        redacted_fraction=round(float((allowed==0).mean()),3)))
    print(json.dumps(out))


if __name__=="__main__":
    main()
