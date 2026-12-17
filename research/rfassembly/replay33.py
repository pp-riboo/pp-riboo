"""Repeat the full validation. Keep every deviation, including FP32 reduction order, visible."""
from fit33 import *
def repeat33(model,head,dev,key,repeats=2):
    accum=[]
    for step in range(repeats):
        torch.manual_seed(SCHEME33['seed']+184)
        rows=[]
        with torch.inference_mode():
            for i in range(0,dev.count,16):
                ix=np.arange(i,min(dev.count,i+16))
                x,r,y,k,c=sample33(dev,ix,jitter=True,force_neutral=key=='neutral')
                obs,h=live33(model,x)
                q=readout33(head,x,r,c,obs,h).softmax(1)
                p=pick33(candidates33(q,r),2)
                ind=torch.arange(len(ix),device='cuda')[:,None]
                p['g']=y[ind,0,p['y'],p['x']]
                p['kind']=k;p['expected']=(y==2).sum((1,2,3))
                rows.append({name:v.cpu().numpy()for name,v in p.items()})
        accum.append(merge33(rows))
    return accum
def calc33(z):
    result=estimate33(z)
    result['fingerprint']=hashlib.sha256(np.round(z['confidence'],5).tobytes()+z['number'].tobytes()).hexdigest()
    return result
def replay33():
    cv2.setNumThreads(1);torch.set_num_threads(2)
    model,head=load33()
    dev=data33('dev')
    ref=read33()['chosen']
    original=ref['validation']['scores']
    checks={}
    for key in ('jitter','neutral'):
        s,t=repeat33(model,head,dev,key)
        records=[calc33(s),calc33(t)]
        exact=[p==original[key]for p in records]
        delta={name:float(np.abs(s[name].astype(float)-t[name].astype(float)).max())for name in s}
        changes=[{category:{k:[x[category][k],v]for k,v in original[key][category].items() if v!=x[category][k]}for category in ['synthetic','group']}for x in records]
        print(key,exact,delta,changes,flush=True)
        checks[key]=dict(strict_equal=exact,repeated=records,difference_from_training=changes,repeat_difference=delta)
    frozen_file(WEIGHTS33/'reload_diagnostic.json',dict(hash=sha09(COMPLETE33),checks=checks,program=sha09(A/'replay33.py')))
if __name__=='__main__':replay33()
