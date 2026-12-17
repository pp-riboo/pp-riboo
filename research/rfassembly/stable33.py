"""Independent repeatability check. Keep the original failed fingerprint and enforce exact stable replays."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from replay33 import *
def deterministic33():
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    cv2.setNumThreads(1);torch.set_num_threads(2)
def stable33():
    deterministic33()
    model,head=load33()
    dev=data33('dev')
    ref=read33()['chosen']
    original=ref['validation']['scores']
    evidence=WEIGHTS33/'reload_diagnostic.json'
    assert read09(evidence)['hash']==sha09(COMPLETE33)
    checks={}
    for key in ('jitter','neutral'):
        s,t=repeat33(model,head,dev,key)
        a,b=calc33(s),calc33(t)
        exact={k:bool(np.array_equal(s[k],t[k]))for k in s}
        changes={category:{k:[a[category][k],v]for k,v in original[key][category].items() if v!=a[category][k]}for category in ['synthetic','group']}
        print(key,exact,changes,flush=True)
        assert a==b and all(exact.values())
        # The selection merit and all rates/counts from training must be preserved.
        for kind,vals in changes.items():
            for k,(x,y) in vals.items():
                assert k=='cut'and abs(x-y)<1e-5,(k,x,y)
        info={k:hashlib.sha256(v.tobytes()).hexdigest()for k,v in s.items()}
        checks[key]=dict(output=a,hashes=info,difference_from_training=changes,training_fingerprint_equal=a['fingerprint']==original[key]['fingerprint'])
    frozen_file(FINAL33,dict(state=sha09(COMPLETE33),epoch=ref['epoch'],report=checks,
         setup=codes24('replay33 stable33'),initial_failed_match=sha09(evidence),
         verification='Training snapshot fingerprint differs in last-place sums. See reload_diagnostic. Require two full deterministic replays with identical per-frame scores, slot IDs, and locations, and training counts/utility preserved. No retrospective alteration to the optimizer or log.'))
    print('deterministic replays verified',ref['epoch'],flush=True)
if __name__=='__main__':stable33()
