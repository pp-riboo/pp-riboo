"""Recover per-site predictions with fixed camera, unchanged RF model and preregistered comparison arms."""
from fit35 import *
from palette35 import colors35,mix35,RELATE35
from aligned35 import aligned35,CTRL35,PRED35,PROTOCOL35,rule_align35
from policy34 import confirm34,setting34,HOLD34
OUT35=S35/'forecast'
SEAL35=S35/'published.json'
ALL35=S35/'all-predictions.json'
ARMS35=[mode+'-'+key for mode in ('warm','course')for key in KEYS35]
def forecast_rules35(phase):
    assert read09(PROTOCOL35)==rule_align35()
    assert read09(RECORD35)==pack35()
    p=runfolder35(phase)
    assert read09(p/'reloaded.json')['hash']==sha09(p/'epochs.json')
    return dict(material=RELATE35,code=codes24('estimates35 fit35 localize35 expert35 regions35 crops35 aligned35 refocus35 palette35'),
        local=sha09(p/'reloaded.json'),control=sha09(CTRL35),arm=phase,check=sha09(RECORD35),
        scope='Supply the identical estimated crop to an upper-surface verifier and a verifier also given the projected contents after removal. Store evidence before opening comparison labels. No application deployment.')
def out35(phase,z,i,k):
    return OUT35/phase/z/(str(i)+'-'+k+'.npz')
def readlocal35(phase,z,i,style,arm):
    catalog=read09(OUT35/phase/(z+'.json'))
    file=out35(phase,z,i,style);m=file.with_suffix('.json')
    assert catalog['setup']==sha09(OUT35/phase/'configuration.json')and catalog['outputs'][file.stem]==sha09(m)
    raw=load30(file,read09(m)['hash'])
    return break35(raw,arm)
def forecast35(phase,z):
    assert z in ['dev','next','history','bird','unicorn']
    if z!='dev':
        from choose35 import verify_selected35
        verify_selected35()
    deterministic33();seed25(SEED35);tic=perf_counter()
    description=OUT35/phase/'configuration.json'
    frozen_file(description,forecast_rules35(phase))
    models={k:trained35(phase,k).requires_grad_(False)for k in KEYS35}
    store={}
    for j,i in enumerate(scenes35(z)):
        for style in kinds34(z,i):
            p=out35(phase,z,i,style);meta=p.with_suffix('.json')
            camera=sha09(paths35(z,i).with_suffix('.json'))
            if not meta.exists():
                if z=='history':reg=buildcrop35(z,i,None,style)
                else:reg=region_after35(z,i,style)
                assert not ('gold'in reg or 'positive'in reg or 'weight'in reg)
                output={}
                if style=='color':
                    support=colors35(reg)
                    output.update({'palette__'+n:v for n,v in support.items()})
                for k,model in models.items():
                    measured=localize35(model,reg,k=='behind',style=='color')
                    output.update({k+'__'+n:v for n,v in measured.items()})
                    if style=='color':
                        neutral=localize35(model,reg,k=='behind',False)
                        blended=mix35(measured,neutral,support)
                        output.update({('neighbor_'+k)+'__'+n:v for n,v in blended.items()})
                        output.update({('bare_'+k)+'__'+n:v for n,v in neutral.items()})
                file=save30(p,output,S35)
                frozen_file(meta,dict(setup=sha09(description),pose=camera,hash=file,images=len(reg['lengths'])))
            note=read09(meta)
            assert note['setup']==sha09(description)and note['pose']==camera and note['hash']==sha09(p)
            store[p.stem]=sha09(meta)
        if j==0 or (j+1)%12==0:print('local inspection',phase,z,j+1,int(perf_counter()-tic),'s',flush=True)
    frozen_file(OUT35/phase/(z+'.json'),dict(setup=sha09(description),outputs=store))
    print('predicted',phase,z,len(store),'batches',flush=True)
if __name__=='__main__':
    for k in sys.argv[1:]:forecast35(*k.split(':'))
