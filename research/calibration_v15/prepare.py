import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from roi import *
from segment import load_segment
from geometry import rgb
from PIL import ImageDraw

def main():
    setup();c=Cache();real=[i for i,r in enumerate(c.rows) if r['domain']=='real'];align=read(R/'pose_v6/results/lego/alignments.json');by={r['path']:i for i,r in enumerate(c.rows)};seg=load_segment();probs=torch.zeros(len(c.rows),1,96,96)
    if (ROOT/'cache/prepared.json').exists():raise RuntimeError('Existing feature cache preserved')
    with torch.inference_mode():
        for j in range(0,len(real),16):
            ids=real[j:j+16];x=torch.stack([torch.from_numpy(rgb(R/c.rows[i]['path'])[0]).permute(2,0,1) for i in ids]).cuda().float();x=F.interpolate(x,(256,256),mode='bilinear',align_corners=False);probs[ids]=F.interpolate(seg(x).sigmoid(),(96,96),mode='bilinear',align_corners=False).cpu()
    masks=torch.zeros_like(probs);metadata=[];rawall=torch.zeros(len(c.rows),54);rawroi=torch.zeros(len(c.rows),109)
    for i in real:
        ref=by[align[i]['reference']];masks[i],meta=region(probs[i],probs[ref],align[i],c.t['valid'][i]);metadata.append({'path':c.rows[i]['path'],'reference':c.rows[ref]['path'],**meta})
    for j in range(0,len(real),16):ids=real[j:j+16];x,v,_=c.inputs(ids);rawall[ids]=describe(x,v).cpu();rawroi[ids]=roi_describe(x,v,masks[ids].cuda()).cpu()
    torch.save({'all':rawall,'roi':rawroi,'seg_probs':probs,'regions':masks},ROOT/'cache/features.pt');dump(ROOT/'results/region-metadata.json',metadata);dump(ROOT/'cache/prepared.json',{'protocol_sha256':sha(ROOT/'protocol.json'),'segmentation_sha256':sha(ROOT/'results/segmentation.pt'),'source_sha256':sha(Path(__file__)),'roi_sha256':sha(ROOT/'roi.py'),'features_sha256':sha(ROOT/'cache/features.pt'),'real_images':len(real),'fallbacks':sum(r['fallback'] for r in metadata)})
    for cat in ['Pig','Elephant']:
        ids=[i for i in c.ids(cat,'test') if not c.rows[i]['label']];sheet=Image.new('RGB',(3*180,200*len(ids)),'white');draw=ImageDraw.Draw(sheet)
        for y,i in enumerate(ids):
            a=Image.fromarray(rgb(R/c.rows[i]['path'])[0]).resize((180,180));q=Image.fromarray((probs[i,0].numpy()*255).astype('uint8')).convert('RGB').resize((180,180));u=Image.fromarray((masks[i,0].numpy()*255).astype('uint8')).convert('RGB').resize((180,180))
            for x,(p,label) in enumerate([(a,'normal query'),(q,'learned foreground'),(u,'query+normal union')]):sheet.paste(p,(180*x,200*y));draw.text((180*x,200*y+182),label,fill='black')
        sheet.save(ROOT/'previews'/f'{cat}-foreground.png')
    print('prepared',len(real),'images; fallback',sum(r['fallback'] for r in metadata),flush=True)
if __name__=='__main__':main()
