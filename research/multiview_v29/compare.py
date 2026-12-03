"""Frozen older-model comparison on newly acquired held normal-consistency frames."""
from run import *
import importlib.util
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
@torch.no_grad()
def main():
    assert (OUT/'frozen.json').exists();assert not (OUT/'baseline-new-frames.json').exists()
    old27=module('old27',ROOT/'research/omr_error_v27/predict.py');old28=module('old28',ROOT/'research/pair_local_v28m/core.py')
    ck27=torch.load(ROOT/'research/omr_error_v27/results/mixed.pt',weights_only=True);net27=old27.Net().cuda().eval();net27.load_state_dict(ck27['state'])
    ck28=torch.load(ROOT/'research/pair_local_v28/results/selected.pt',weights_only=True);net28=old28.Net().cuda().eval();net28.load_state_dict(ck28['state'])
    rows=[r for r in read(AREA/'records.json') if r['split']=='test' and r['source']!='public_real_MAD'];result=[]
    for r in rows:
        with Image.open(ROOT/r['image']) as im,Image.open(ROOT/r['references'][0]) as ref:
            def t27(im):
                x=torch.from_numpy(np.array(im.convert('RGB').resize((160,160)),copy=True)).permute(2,0,1)[None].float().cuda()/255
                return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
            s27=float(net27(t27(im),t27(ref))[0].sigmoid()[0]);q,a,b,_,_=old28.pair(im,ref);s28=float(net28(*[old28.tensor(x)[None].cuda() for x in (q,a,b)])[0].sigmoid()[0])
        result.append(dict(image=r['image'],category=r['category'],reference=r['references'][0],v27_score=s27,v27_flag=s27>=ck27['threshold'],v28_score=s28,v28_flag=s28>=ck28['threshold']))
    write(OUT/'baseline-new-frames.json',dict(scope='New frames of previously held object sequences, reference-consistency warning count, NOT true missing detection or new-object independence',v8='Not applicable: frozen v8 category-specific classifiers only support six MAD categories',v27=dict(warnings=sum(r['v27_flag'] for r in result),count=len(result)),v28=dict(warnings=sum(r['v28_flag'] for r in result),count=len(result)),reference_policy='one fixed normal support per sequence, first preselected support; weights/thresholds unchanged',rows=result))
    print('Frozen baseline new frames:',{v:sum(r[v+'_flag'] for r in result) for v in ('v27','v28')},'/',len(result),flush=True)
if __name__=='__main__':main()
