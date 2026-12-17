"""Optional error-free RGB references. Do not learn from the product under inspection."""
from surface09 import *
from references09 import refdata
def reduce_pair(photo,shape,kind):
    # 34 auxiliary channels summarizing silhouette agreement, confidence and pose-independent comparison.
    ix=[0,1,2,3,4,6,7,8,9,10,11,12,16,20,21,22,23,24,25,26,27,30,31,32,33,34,35,41,46,47,55,56,59,61]
    return torch.cat([photo,shape[:,ix] if kind=='dual' else torch.zeros_like(photo[:,ix])],1)
def rgb_data(split,kind):
    a=cameradata(split,False)
    x=[]
    for name in dict.fromkeys(r['file'] for r in a['rows']):
        with np.load(D9/f'{name}-refs.npz') as f:x.append(torch.from_numpy(f['x']).cuda())
    z=torch.cat(x)
    assert z.shape==a['x'].shape
    a['x']=reduce_pair(z,a['x'],kind)
    return a
def fit_rgb():
    torch.set_num_threads(2)
    assert not (D9/'sealed.json').exists()
    lead=open_ranks()[0]
    base_data=cameradata('dev',False)
    response=heat9([netfocus(lead['kind'],f) for f in lead['files']],base_data['x'])
    for kind in ['photos','dual']:
        output=D9/f'matched-{kind}.json'
        if output.exists():continue
        data=rgb_data('train',kind);val=rgb_data('dev',kind)
        scale=stat9(data['x']);flags=observable_flags(val['x'])[0]
        checks=[60,120,210,320,450]
        seeds=[]
        for seed in (90524,90525,90549):
            seeds.append(trained_surface(data,val,scale,seed,kind,checks))
            print(kind,seed,flush=True)
        results=[]
        for step in checks:
            files=[r[step] for r in seeds]
            z=heat9([detail_net(kind,f) for f in files],val['x'])
            for weight in ([1.] if kind=='photos' else [.5,1.]):
                v=surface_report(weight*z+(1.-weight)*response,val,flags)
                results.append(dict(kind=kind,step=step,files=files,weight=weight,metric=v))
        save09(output,results)
        r=max(results,key=lambda v:v['metric']['utility'])
        s=r['metric']
        print('bank',kind,r['step'],r['weight'],s['utility'],s['raw_auc'],s['partial_auc'],[s['detail'][k] for k in ('raw','pair_partial1','pair_crop1','blind_visible','blind_clear_negative')],flush=True)
        del data,val
if __name__=='__main__':fit_rgb()
