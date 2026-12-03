"""Local diagnostic figure from fit-normal public photos, excluded from release."""
from geometry import *
from PIL import ImageDraw
def main():
    rows=read(ROOT/'results/lego/alignments.json');records={r['path']:r for r in read(ROOT/'results/lego/records.json')};selected=[]
    for cat in ['Bird','Elephant','Unicorn']:
        row=next((r for r in rows if r['success'] and records[r['path']]['category']==cat and records[r['path']]['role']=='fit'),None)
        if row:selected.append(row)
    if not selected:return
    canvas=Image.new('RGB',(384*3,408*len(selected)),(245,245,245));draw=ImageDraw.Draw(canvas)
    for i,r in enumerate(selected):
        q,_=rgb(R/r['path']);ref,_=rgb(R/r['reference']);aligned,_=warp(ref,r)
        for j,(a,title) in enumerate([(q,'Query / '+records[r['path']]['category']),(ref,'Normal reference'),(aligned,'2D aligned reference')]):
            draw.text((j*384+8,i*408+5),title,fill=(0,0,0));canvas.paste(Image.fromarray(a),(j*384,i*408+24))
    path=ROOT/'cache/alignment-preview.png';canvas.save(path);print('Saved project-local fit-normal QA figure')
if __name__=='__main__':main()
