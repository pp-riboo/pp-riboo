"""Single-weights interpolation on development splits only. No runtime ensemble or model routing."""
from fit45 import *
SOUP45=ROOT45/'interpolation'
RULES45=SOUP45/'settings.json'
PICK45=SOUP45/'decision.json'
SAFE45=SOUP45/'checked.json'
MERIT45=dict(grid=[.125,.25,.375,.5,.625,.75,.875],
   goal='Interpolate each development-representative endpoint toward the initial local verifier. Does a single set of weights preserve the established synthetic task and carry some physical learning? A WiSE-FT-inspired check, not a claim of zero-shot training.',
   mechanism='Combine corresponding floating tensors of identically initialized local networks. Both descendants share the entire architecture, training split and prior. New tensor = original plus alpha times the trained displacement. Non-float buffers must match. No interpolation of already computed scores.',
   selection='Adopt only if all existing development gates in 45 are satisfied. Among qualifying endpoints and interior points keep the largest merit. Prefer the earlier result in a tie. If no interpolation qualifies, keep the original 45 decision. Retain a separate highest-merit interior point only for diagnosis.',
   separation='No evaluation images, residuals, labels or threshold changes in this stage. Record scoring at the original operating point as well as the development calibrations. No automatic deployment.')
def rules45():
    assert read09(INIT45)['protocol']==detail45()
    return dict(rule=MERIT45,before=sha09(INIT45),program=codes24('merge45 fit45 curriculum45 tally45'),automatic=False)
def interpolate45(base,delta,alpha):
    assert set(base)==set(delta) and 0<alpha<1.
    out={}
    for key,v in base.items():
        assert delta[key].shape==v.shape and delta[key].dtype==v.dtype
        if v.is_floating_point():out[key]=torch.lerp(v,delta[key],float(alpha))
        else:
            assert torch.equal(v,delta[key])
            out[key]=v
    m=build_net35();m.load_state_dict(out,strict=True)
    return m.eval().requires_grad_(False)
def endpoints45():
    assert read09(RELOAD45)['direction']==sha09(LEDGER45)
    assert read09(RULES45)==rules45()
    return verify45()
def identifier45(z):
    return dict(arm=z['arm'],signature=z['signature'],epoch=z['epoch'],alpha=z.get('alpha',1.))
def network45(q):
    if q['arm']!='interior':return load45(q)
    ref=endpoints45()['representatives']
    res=interpolate45(raw28(load45(ref['v39'])),raw28(load45(ref[q['from_arm']])),q['alpha'])
    assert digest28(res)==q['signature']
    return res
def make_choice45(plan,trials):
    start=plan['representatives'][plan['pick']]
    pool=[item for item in trials if not item['blocked']]
    best=max(pool or trials,key=lambda z:z['metrics']['merit'])
    key='interior' if pool and best['metrics']['merit']>start['metrics']['merit']else plan['pick']
    return dict(pick=key,representatives={**plan['representatives'],'interior':best})
def decision45b():
    assert read09(SAFE45)['report']==sha09(PICK45)
    q=read09(PICK45)
    assert q['weights']==sha09(RELOAD45)and q['settings']==sha09(RULES45)
    plan=endpoints45()
    assert q['chosen']==make_choice45(plan,q['trials'])
    return q['chosen']
def sweep45():
    init38();tic=perf_counter()
    plan=endpoints45();orig=plan['representatives']['v39']
    cad=load39();real=dev45();parent=raw28(load45(orig));records=[]
    for endpoint in TRAIN45['arms']:
        prior=plan['representatives'][endpoint]
        newer=raw28(load45(prior))
        for j,alpha in enumerate(MERIT45['grid']):
            path=SOUP45/('%s-%d.json'%(endpoint,j))
            if not path.exists():
                model=interpolate45(parent,newer,alpha)
                evaluation=score45(model,cad,real,orig['metrics']['cad']['cut'])
                item=dict(arm='interior',from_arm=endpoint,epoch=prior['epoch'],alpha=alpha,metrics=evaluation,signature=digest28(model),
                    blocked=qualifies45(orig['metrics'],evaluation))
                frozen_file(path,dict(settings=sha09(RULES45),after=sha09(RELOAD45),item=item))
            state=read09(path)
            assert state['settings']==sha09(RULES45)and state['after']==sha09(RELOAD45)
            trial=state['item']
            records.append(trial)
            print(endpoint,alpha,brief45(trial['metrics']),trial['blocked'],round(perf_counter()-tic,1),'s',flush=True)
    result=make_choice45(plan,records)
    frozen_file(PICK45,dict(settings=sha09(RULES45),weights=sha09(RELOAD45),trials=records,chosen=result))
    which=result['representatives']['interior']
    m=network45(which)
    outcome=score45(m,cad,real,orig['metrics']['cad']['cut'])
    assert outcome==which['metrics']
    path=SOUP45/'validation-weights.safetensors'
    if not path.exists():save_file(raw28(m),str(path))
    test=build_net35();test.load_state_dict(load_file(str(path)),strict=True)
    assert digest28(test)==which['signature']
    frozen_file(SAFE45,dict(report=sha09(PICK45),snapshot=identifier45(which),weights=sha09(path),confirmed=True))
    checked=decision45b()
    print('selected',checked['pick'],identifier45(checked['representatives'][checked['pick']]),flush=True)
if __name__=='__main__':
    for cmd in sys.argv[1:]:
        if cmd=='register':
            frozen_file(RULES45,rules45());print('interpolation preregistered on development inputs')
        elif cmd=='sweep':sweep45()
        else:raise ValueError('unknown procedure')
