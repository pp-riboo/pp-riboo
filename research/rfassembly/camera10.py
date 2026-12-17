"""Real smartphone frames from a fixed 384 square center crop and their separate scoring annotations."""
from source10 import *
from acquire10 import fmt10,X
from concurrent.futures import ThreadPoolExecutor
import io
def matching(row):
    return row['inlier']>=.90 and row['mid']<=1.0 and .09<=row['added']<=.85
def accepted(split):
    data=read09(T/(split+'-matches.json'))
    return [d for d in data if matching(d)]
def frame_names(n):
    split=role(n)
    if split=='audit':
        assert (T/'model-lock.json').is_file()
        return want()[n]
    return samples(seq_stems(n),18 if split=='train' else 12)
def block(n,stem,typ):
    if role(n)=='audit':
        assert (T/'model-lock.json').is_file()
        suffix='txt' if typ in ('pose','intrinsic')else 'png'
        file=X/n/typ/(stem+'.'+suffix)
        assert sha09(file)==read09(T/'capture-lock.json')['files'][file.relative_to(T).as_posix()]
        return file.read_bytes()
    suffix={'image':'jpg','pose':'txt','intrinsic':'txt','mask':'png'}[typ]
    return fmt10(existing(n,typ+'/'+stem+'.'+suffix),typ)
def rgb(n,stem):
    a=cv2.imdecode(np.frombuffer(block(n,stem,'image'),'u1'),cv2.IMREAD_COLOR)
    assert a.shape==(384,384,3)
    return a[:,:,::-1].copy()
def score_mask(n,stem):
    a=cv2.imdecode(np.frombuffer(block(n,stem,'mask'),'u1'),cv2.IMREAD_GRAYSCALE)
    assert a.shape==(384,384)
    return (a>0).astype('u1')
def pose_for_grading(n,stem):
    E=np.loadtxt(io.BytesIO(block(n,stem,'pose')))
    K=np.loadtxt(io.BytesIO(block(n,stem,'intrinsic')))
    E[:3,3]*=1000;K[0,2]-=240;K[:2]*=(384/1440)
    return E,K
def bank(split):
    return sorted({d[k] for d in accepted(split) for k in ('start','goal')})
def make_source(split):
    assert split in ('train','dev','audit')
    cv2.setNumThreads(1)
    files=[];hashes=set()
    for n in bank(split):
        folder=T/'square'
        path=folder/(n+'.npz')
        folder.mkdir(exist_ok=True,parents=True)
        if not path.exists():
            with ThreadPoolExecutor(4) as ex:
                frames=np.stack(list(ex.map(lambda k:rgb(n,k),frame_names(n))))
                if split!='audit':
                    masks=np.stack(list(ex.map(lambda k:score_mask(n,k),frame_names(n))))
                else:masks=np.empty(0,np.uint8)
            with path.open('xb')as out:np.savez(out,im=frames,y=masks)
        with np.load(path,allow_pickle=False)as data:
            images=data['im'];assert len(images)==len(frame_names(n))
            if split=='audit':assert data['y'].size==0
        keys=[hashlib.sha256(im.tobytes()).hexdigest()for im in images];hashes.update(keys)
        files.append([n,sha09(path),keys])
    assert len(hashes)==sum(len(f[-1]) for f in files)
    for k in ('train','dev'):
        path=T/(k+'-rgb.json')
        if k!=split and path.exists():assert not {x for _,_,h in read09(path) for x in h}&hashes
    frozen_file(T/(split+'-rgb.json'),files)
    print('camera',split,len(accepted(split)),len(files),len(hashes),flush=True)
def read_bank(split):
    for name,dig,_ in read09(T/(split+'-rgb.json')):
        assert role(name)==split
        f=T/'square'/(name+'.npz')
        assert sha09(f)==dig
        with np.load(f,allow_pickle=False)as d:
            im=d['im'];y=d['y']
        yield name,im,y
if __name__=='__main__':
    import sys
    for split in sys.argv[1:]:make_source(split)
