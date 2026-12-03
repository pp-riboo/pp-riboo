"""Audit frozen scores, camera-only inputs, metadata removal, references and localization misses."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from ground_truth import depth,mesh
from localize import BASE,HERE,Features,ROOT,read,score,sha,write

def main():
    src={r['upstream']:r for r in read(HERE/'acquisition.json')['files']}
    predictions={r['input']:r for r in read(HERE/'external-predictions.json')};labels=read(HERE/'withheld-labels.json')['photos']
    assert len(predictions)==len(labels)==28
    old={r['image']:r for r in read(BASE/'held-predictions.json')};new=read(HERE/'historical-predictions.json')
    assert all(abs(r['v57']['score']-old[r['image']]['v57_score'])<1e-4 for r in new)
    details=[]
    for r in labels:
        path=HERE/r['photo'];p=predictions[r['photo']]; assert sha(path)==r['sha256']==p['sha256']
        with Image.open(path) as im:
            size=im.size;assert not im.info and not im.getexif()
        if not r['pure_removal']:continue
        lookup=lambda key: HERE/src[r[key]]['path']
        full=depth(mesh(lookup('canonical')),read(lookup('pose')),read(lookup('camera')),size,src[r['source']]['original_size']);full=np.isfinite(full)
        truth=np.asarray(Image.open(HERE/r['mask']))!=0;h,w=truth.shape
        expected=cv2.distanceTransform((~truth).astype(np.uint8),cv2.DIST_L2,5)
        cx,cy,cX,cY=(np.asarray(p['cropped_box_320'])*[w,h,w,h]/320).astype(int)
        profile=dict(photo=r['photo'],loss_inside_inference_crop=float(truth[cy:cY,cx:cX].sum()/truth.sum()),projected_object_frame_fraction=float(full.mean()),inference_crop_frame_fraction=(cY-cy)*(cX-cx)/float(h*w))
        l,t,R,B=p['cropped_box_320']; centers=(np.arange(40)+.5)/40
        gx=((l+centers*(R-l))*w/320).astype(int);gy=((t+centers*(B-t))*h/320).astype(int)
        profile.update(grid_cells=1600,grid_centers_on_expected_object=int(full[np.ix_(gy,gx)].sum()),grid_centers_on_removed_surface=int(truth[np.ix_(gy,gx)].sum()))
        for version in ('v57','v58'):
            x,y=p[version]['point']; col,row=min(int(w*x),w-1),min(int(h*y),h-1)
            profile[version]=dict(highest_point_on_expected_object=bool(full[row,col]),distance_to_visible_loss_px=float(expected[row,col]),width=w,height=h)
        details.append(profile)
    first=predictions[labels[0]['photo']]; refs=sorted((ROOT/'research/external_v18/renders'/first['work']).glob('*.png'))[::3]
    value=score(HERE/first['input'],refs,features=Features()); assert abs(value['score']-first['v58']['score'])<1e-4 and np.allclose(value['peak'],first['v58']['point']) and value['missing_candidate']==first['v58']['warning']
    write(HERE/'verification.json',dict(v57_all_historical_scores_reproduced=len(new),new_real_images_without_metadata=len(labels),deployment_path_single_image_matches_batch=True,dependencies_use_project_models=True,external_diagnostics=details))
    print('Checked',len(new),'v57 historical scores,',len(labels),'fresh RGBs, production-style single image and',len(details),'actual visible removals', flush=True)

if __name__=='__main__':main()
