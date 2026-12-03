"""Plot stored scientific comparison values; does not run or tune a model."""
import json
from collections import Counter
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parent
report=json.loads((ROOT/'results/evaluation.json').read_text())
cohorts={}
for cohort in ('exploratory_reused_test','fresh_category_confirmation'):
    rows=[row for row in report['rows'] if row['cohort']==cohort]
    cohorts[cohort]={}
    for method in ('v2','center_memory','foreground_memory','foreground_bidirectional'):
        confusion=Counter();decisions=Counter()
        for row in rows:
            value=row['methods'][method]
            confusion[bool(row['label']),value['distance']>value['threshold']]+=1
            decisions[value['decision']]+=1
        tn,fp,fn,tp=[confusion[key] for key in ((False,False),(False,True),(True,False),(True,True))]
        categories={row['category'] for row in rows}
        cohorts[cohort][method]={'category_mean_auroc':sum(report['per_category'][cat][method]['image_auroc'] for cat in categories)/len(categories),
            'pooled_error_f1':2*tp/max(1,2*tp+fp+fn),'error_true_positive':tp,'error_count':tp+fn,'error_recall':tp/max(1,tp+fn),
            'normal_false_positive':fp,'normal_count':tn+fp,'coverage':sum(n for name,n in decisions.items() if name!='uncertain')/len(rows),
            'decisions':dict(decisions),'missing_as_normal_candidate':sum(row['label'] and row['methods'][method]['decision']=='normal_candidate' for row in rows)}
(ROOT/'results/cohort-summary.json').write_text(json.dumps(cohorts,indent=2),encoding='utf-8')
image=Image.new('RGB',(1280,780),'white');draw=ImageDraw.Draw(image)
font=ImageFont.load_default(size=18);small=ImageFont.load_default(size=15);title=ImageFont.load_default(size=26)
methods=['v2','center_memory','foreground_memory','foreground_bidirectional']
labels=['v2 reference','central crop','foreground memory','fixed primary: bidirectional']
colors=['#3469b0','#7d8790','#27937b','#d56b27']
draw.text((28,16),'MAD-Real: fixed methods, paired image AUROC',font=title,fill='#172534')
draw.text((28,52),'Higher is better. 0.5 reference line. Research scores only; every deployed decision remains uncertain.',font=small,fill='#435361')
for i,(label,color) in enumerate(zip(labels,colors)):
    x=28+i*310;draw.rectangle((x,86,x+16,102),fill=color);draw.text((x+23,84),label,font=small,fill='#172534')
x0,x1=245,1165
for i in range(11):
    x=x0+(x1-x0)*i/10
    draw.line((x,125,x,710),fill='#d7dfe5' if i!=5 else '#8798a4',width=1 if i!=5 else 2)
    draw.text((x-9,718),f'{i/10:.1f}',font=small,fill='#435361')
for i,category in enumerate(['Elephant','Parrot','Pig','Scorpion','Unicorn']):
    y=140+i*112
    draw.text((28,y+12),category,font=font,fill='#172534')
    draw.text((28,y+40),'reused exploratory' if i<3 else 'fresh category check',font=small,fill='#6a7885')
    for j,(method,color) in enumerate(zip(methods,colors)):
        value=report['per_category'][category][method]['image_auroc'];top=y+j*22
        end=x0+(x1-x0)*value
        draw.rectangle((x0,top,end,top+14),fill=color)
        draw.text((end+6,top-2),f'{value:.3f}',font=small,fill='#172534')
draw.text((28,752),'All methods and categories retained; the primary method was chosen before seeing these results.',font=small,fill='#435361')
image.save(ROOT/'comparison-auroc.png')
