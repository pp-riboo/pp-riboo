"""Estimate material agreement using other projected sites only. Never use the suspect part to suppress its own anomaly."""
from crops35 import *
RELATE35=dict(minimum=28,full=.087,off=.24,shade=.53,lower_exposure=.62,upper_exposure=1.42,
    selection='Compute a separate material agreement weight at every site from the other visible projected instances. Trim dark boundaries, low support and suspected occlusion. Compare chroma and robust exposure. Back off to uncolored evidence when fewer than three reliable neighboring sites or the palette is not supported. The possibly missing site is excluded completely.')
def intensity35(rgb):
    return rgb.mean(-1)
def chrome35(x):
    y=x.mean(-1,keepdims=True)
    return (x-y)/(.25+y)
def colors35(d,width=256):
    properties=d['pixels'];areas=d['area']
    accepted=(properties[:,:,:,27]>0)&(properties[:,:,:,3]>107)&(properties[:,:,:,5]<100)
    estimates=[]
    obs=np.zeros((len(areas),3),'f');nominal=obs.copy()
    allow=np.zeros(len(obs),bool)
    for i,pix in enumerate(properties):
        if areas[i]<RELATE35['minimum']:continue
        inner=cv2.erode(accepted[i].astype('u1'),None,iterations=1)>0
        if inner.sum()<8:inner=accepted[i]
        if inner.sum()<6:continue
        sample=pix[inner]
        obs[i]=np.median(sample[:,:3],0)/255.
        nominal[i]=np.median(sample[:,14:17],0)/255.
        allow[i]=True
    n=len(d['lengths'])
    weights=np.zeros((n,width),'f');support=np.zeros((n,width),'i')
    errors=np.full((n,width),np.float32(-1.))
    root=0
    for j,v in enumerate(d['lengths']):
        subset=np.arange(root,root+v);root+=v
        for slot in subset:
            exterior=subset[allow[subset]&(subset!=slot)]
            k=d['number'][slot];support[j,k]=len(exterior)
            if len(exterior)<3:continue
            med=obs[exterior];ref=nominal[exterior]
            light=np.median((intensity35(med)+.04)/(intensity35(ref)+.04)).clip(RELATE35['lower_exposure'],RELATE35['upper_exposure'])
            scaled=(ref*light).clip(0.,1.)
            shift=np.median(med-scaled,axis=0).clip(-.053,.053)
            adjusted=(med-shift).clip(0.,1.)
            hue=np.abs(chrome35(adjusted)-chrome35(scaled)).mean(1)
            brightness=abs(intensity35(adjusted)-intensity35(scaled))
            raw=hue+RELATE35['shade']*brightness
            delta=.68*float(np.median(raw))+.32*float(np.minimum(.45,raw).mean())
            errors[j,k]=delta
            matched=(RELATE35['off']-delta)/(RELATE35['off']-RELATE35['full'])
            weights[j,k]=np.clip(matched,0.,1.)*min(1.,.55+.08*len(exterior))
    return dict(agreement=weights,neighbors=support,material_error=errors)
def mix35(value,neutral,evidence):
    w=evidence['agreement']
    fields={k:np.where(w>=.5,value[k],neutral[k])if k in ('x','y','area')else
                     (w*value[k]+(1.-w)*neutral[k])for k in value}
    assert np.array_equal(value['area'],neutral['area'])and np.array_equal(value['confidence']>=0,fields['confidence']>=0)
    return fields
def check_palette35():
    from regions35 import region_after35
    degree=[];miss=[];count=0
    for i in range(9):
        r=region_after35('dev',i,'color')
        d=colors35(r)
        assign=d['agreement'][r['index'],r['number']]
        degree.append(assign);miss.append(d['material_error'][r['index'],r['number']])
        # Invert exactly one instance's observed colors. Its reference gate is unchanged by construction.
        sel=slice(0,min(len(r['pixels']),1))
        r['pixels'][sel,:,:,:3]=255-r['pixels'][sel,:,:,:3]
        q=colors35(r)
        for k in q:
            assert np.array_equal(q[k][r['index'][sel],r['number'][sel]],d[k][r['index'][sel],r['number'][sel]])
        count+=1
    print('leave-one-out',count,'weights',np.percentile(np.concatenate(degree),[0,10,25,50,75,90,100]).round(3),
         'errors',np.percentile(np.concatenate(miss),[10,25,50,75,90]).round(3),flush=True)
if __name__=='__main__':check_palette35()
