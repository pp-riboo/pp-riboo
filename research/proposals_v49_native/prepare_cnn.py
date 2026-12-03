"""Train/dev only; runtime-matched 640px full frames before RGB target crops."""
from common49 import *
import time


def main():
    assert not(V49/'context-data.pt').exists();setup(4901);start=time.monotonic()
    rows=read(RESEARCH/'alignment_v24/source/real-records.json')
    roles=read(RESEARCH/'target_v48/protocol.json')['development_roles']
    contexts=[];jitters=[];rng=np.random.default_rng(4901)
    for i,row in enumerate(rows):
        path=(RESEARCH/row['path']).resolve();assert path.is_relative_to(RESEARCH) and 'pixie' not in path.as_posix().lower()
        rgb=np.array(Image.open(path).convert('RGB'));mask=np.array(Image.open((RESEARCH/row['mask']).resolve()).convert('L'))>0
        rgb,mask=runtime_resolution(rgb,mask,640)
        yy,xx=np.where(mask);assert len(xx)
        box=np.array([xx.min(),yy.min(),xx.max()+1,yy.max()+1],float)
        contexts.append(tensor(context_crop(rgb,box)))
        width,height=box[2:]-box[:2];dx,dy=rng.uniform(-.1,.1,2)*[width,height]
        jitter=box+np.array([dx,dy,dx,dy]);jitters.append(tensor(context_crop(rgb,jitter,expansion=float(rng.uniform(1.05,1.45)))))
        if (i+1)%800==0:print('v49 intact RGB crop',i+1,'/',len(rows),flush=True)
    selection=[i for i,r in enumerate(rows) if roles[r['sequence']]=='selection']
    calibration=[i for i,r in enumerate(rows) if roles[r['sequence']]=='calibration']
    torch.save(dict(context=torch.stack(contexts),jitter=torch.stack(jitters),selection=torch.tensor(selection),calibration=torch.tensor(calibration)),V49/'context-data.pt')
    write(V49/'context-manifest.json',dict(source_sha256=sha(RESEARCH/'alignment_v24/source/real-records.json'),
          rows=[dict(sequence=r['sequence'],role=roles[r['sequence']],source=r['path']) for r in rows],
          train_photos=3429,selection_photos=len(selection),calibration_photos=len(calibration),
          no_test_pixels=True,source_crops_keep_rgb=True,synthetic_jitter=True,
          input_long_edge=640,source_to_runtime_resolution_matched=True,
          changed_variable='resize full RGB/mask to long edge640 before bbox extraction and context crop',
          cache_sha256=sha(V49/'context-data.pt'),sources={n:sha(V49/n) for n in ['common49.py','prepare_cnn.py']},seconds=time.monotonic()-start))
    print('V49 CONTEXT CACHE READY',flush=True)


if __name__=='__main__':main()
