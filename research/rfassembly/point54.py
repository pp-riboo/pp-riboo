"""Local interactive view of the frozen 54 ranking. No writes or target-stage input.
This adapter converts NumPy scalar offsets to native float for OpenCV pointPolygonTest.
Only the visual outline is computed after ranking. Failure to render a contour must
not replace a successful match or fabricate an outline.
"""
import cv2
import torch
from find54 import point54, frame54, catalog54, cut27, detect27, hit54, order54, slices27

def outline54(binary_mask, box, col, row, width, height):
    sy,sx=slices27(box)
    dx,dy=int(sx.start),int(sy.start)
    point=(float(col-dx),float(row-dy))
    contours,_=cv2.findContours(binary_mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    inside=[c for c in contours if cv2.pointPolygonTest(c,point,False)>=0]
    if not inside:
        return []
    polygon=cv2.approxPolyDP(max(inside,key=cv2.contourArea),.6,True)
    if not 3<=len(polygon)<=512:
        return []
    return [[round((float(a)+dx+.5)/width,6),round((float(b)+dy+.5)/height,6)] for a,b in polygon[:,0]]

@torch.inference_mode()
def identify54(engine, raw, x, y):
    point54(x,y)
    rgb=frame54(raw)
    height,width=rgb.shape[:2]
    bank=catalog54()
    w,h=engine.vision.backbone,engine.vision.identity
    q=cut27(detect27(w.net,[rgb])[0]['center'])
    col,row=int(x*width),int(y*height)
    pos=hit54(q,col,row)
    fields=dict(automatic=False,product='31146',source='photo_shape',classes=len(bank.keys))
    if pos is None:
        return dict(**fields,status='NO_MASK',suggestions=[],outline=[],
                    notice='이 지점의 부품 윤곽을 찾지 못했어요. 더 가까이 찍거나 부품 가운데를 눌러 주세요.')
    pred=order54(w,h,q.crops[pos:pos+1])[0][0]
    suggestions=[bank.plan['all'][bank.keys[i]] for i in pred]
    edges=outline54(q.masks[pos],q.boxes[pos],col,row,width,height)
    return dict(**fields,status='CANDIDATES',suggestions=suggestions,outline=edges,
                notice='모양이 비슷한 후보예요. 자주 틀리니 원본과 비교하고 맞는 부품이 있을 때만 고르세요.')
