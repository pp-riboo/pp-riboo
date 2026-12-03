import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from image_decision import *
from geometry import rgb,warp
from PIL import ImageDraw

def main():
    setup();v13=R/'stability_v13';c=Cache();raw=torch.load(v13/'cache/image-features.pt',weights_only=True);align=read(R/'pose_v6/results/lego/alignments.json');selection=read(v13/'results/image/selection.json');dec=read(v13/'results/image/decisions.json')['image-ensemble-original'];out={}
    for cat in ['Pig','Elephant']:
        members=[torch.load(v13/'results/image'/selection[str(s)][cat]['checkpoint'],weights_only=True) for s in SEEDS];groups={};contributions=[]
        for role,label in [('calibration',0),('test',0),('test',1)]:
            ids=[i for i in c.ids(cat,role) if c.rows[i]['label']==label];logits=[];rawpart=[];relativepart=[];bias=[]
            for b in members:
                inp=image_input(b,raw[ids]);con=inp.double()*b['weight'];rawpart.append(con[:,:54].sum(1));relativepart.append(con[:,54:].sum(1));bias.append(float(b['bias']));logits.append(predict_image(b,raw[ids]));
            ss=torch.stack(logits).mean(0).sigmoid();groups[f'{role}_{label}']={'count':len(ids),'scores':ss.tolist(),'mean_raw_logit_contribution':float(torch.stack(rawpart).mean()),'mean_relative_logit_contribution':float(torch.stack(relativepart).mean()),'mean_bias':float(np.mean(bias)),'registration_success':sum(c.align[i]['original_success'] for i in ids)}
        ids=[i for i in c.ids(cat,'test') if not c.rows[i]['label']];sheet=Image.new('RGB',(4*180,len(ids)*200),'white');draw=ImageDraw.Draw(sheet)
        for row,i in enumerate(ids):
            a,_=rgb(R/c.rows[i]['path']);ref,_=rgb(R/align[i]['reference']);w,v=warp(ref,align[i]);diff=np.clip(np.abs(a.astype(float)-w.astype(float))*2,0,255).astype('uint8')
            for col,(pic,title) in enumerate([(a,'normal query'),(ref,'normal reference'),(w,'affine aligned'),(diff,'absolute RGB x2')]):sheet.paste(Image.fromarray(pic).resize((180,180)),(col*180,row*200));draw.text((col*180,row*200+181),f'{title} #{row}',fill='black')
        sheet.save(ROOT/'previews'/f'{cat}-normal-reference.png');out[cat]={'threshold':dec[cat]['threshold'],'groups':groups}
    dump(ROOT/'results/v13-error-audit.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
