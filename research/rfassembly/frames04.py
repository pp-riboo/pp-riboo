from generate import *
V=P/'v04'
V.mkdir(exist_ok=True)
protocol=read(A/'protocol04.json')
def frames():
    rows=read(R/'assembly_real_v57/manifest.json')
    for name,indices in [('Bird',[0,28,42]),('Parrot',[0,27]),('Scorpion',[0,28]),('Unicorn',[0,11]),('Pig',[0,2]),('Elephant',[0,3])]:
        candidates=[p for p in rows if p['category']==name and not p['label']]
        for k in indices:
            item=candidates[k];f=(R.parent/item['image']).resolve()
            assert f.is_relative_to(R) and sha(f)==item['sha256']
            split=item['split']
            assert name in protocol['holdout' if split=='test' else split]
            im=cv2.imread(str(f))
            assert im.shape[0]==im.shape[1]
            size=im.shape[0]
            yield name+str(k),split,cv2.resize(im,(640,640),interpolation=cv2.INTER_AREA)[:,:,::-1].copy(),item['sha256']
if __name__=='__main__':
    for name,s,im,h in frames():
        print(name,s)
        assert cv2.imwrite(str(V/(name+'.png')),im[160:480,160:480,::-1])
