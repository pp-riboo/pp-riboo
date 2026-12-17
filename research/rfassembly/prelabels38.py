"""Join historical records only AFTER all 145 single-photo guesses across 96 manual states were committed."""
from sealed37 import predictions37,earlier37,overview37,readchoice37,OUTPUT37,book37,sha09,NS,frozen_file,PRIVATE37
from source10 import R,A
import numpy as np,json,sys
PRIORAUDIT37=PRIVATE37/'stage-check.json'
def historical37():
    q=predictions37()
    identifiers=earlier37(True)
    f=R/'truck_step61/private/photo-manual-audit.json'
    assert f.resolve()==f and not f.is_symlink()
    rows=json.loads(f.read_text(encoding='utf-8-sig'))
    assert str(rows['manual_pdf_id'])=='6497655'
    by_id={x['id']:x for x in rows['normal']+rows['wrong']}
    assert len(by_id)==145 and set(by_id)==set(identifiers)
    table=[]
    for key in identifiers:
        x=by_id[key]
        if 'candidate_steps'in x:
            choices=x['candidate_steps']
            goal=choices[0]if x['step_status']=='single_visible_step'else None
            entry=dict(status=x['step_status'],normal=True,options=choices,goal=goal)
        else:
            entry=dict(status=x['status'],normal=False,options=[],goal=x['filename_step'],case=x['filename_case'],view=x['view'])
        assert all(isinstance(v,int)and 1<=v<=63 for v in entry['options'])
        assert entry['goal']is None or 1<=entry['goal']<=63
        table.append(entry)
    return q,table
def prior_summary37():
    guess,rows=historical37()
    selected,cut=readchoice37()
    book=book37('build')
    report={}
    for status in ['single_visible_step','multiple_steps_possible','completed_visible_component']:
        indices=[i for i,row in enumerate(rows)if row['status']==status]
        valid=[[book.index('truck-%02d'%j)for j in rows[i]['options']]for i in indices]
        scores=overview37(indices,valid,guess)
        wrong=0;near=0
        for i,accepted in zip(indices,valid,strict=True):
            p=guess[selected+'_order'][i,0]
            other=not book[p].startswith('truck-')
            wrong+=int(other)
            near+=int(not other and min(abs(int(p)-a)for a in accepted)<=2)
        report[status]=dict(results=scores,other_booklet=wrong,within_two=near)
        print(status,'n',len(indices),[(k,d['first'],d['three'],d['nine'])for k,d in scores.items()],flush=True)
        print('primary',scores[selected],'nearest within two',near,'other booklet',wrong,flush=True)
    suspect=[i for i,row in enumerate(rows)if not row['normal']]
    intended=[book.index('truck-%02d'%rows[i]['goal'])for i in suspect]
    top=guess[selected+'_order'][suspect]
    report['intended_on_errors']=dict(n=len(top),first=sum(int(q[0]==r)for q,r in zip(top,intended,strict=True)),
           three=sum(int(r in q[:3])for q,r in zip(top,intended,strict=True)),
           caveat='Intended step for nonconforming constructions is additional context, not a unique visual label. Never counted as step accuracy.')
    frozen_file(PRIORAUDIT37,dict(source=sha09(OUTPUT37),checks=sha09(A/'prelabels38.py'),method=selected,entries=report,
           scope='Old project audit of cropped photos, with tentative manual visual matches. No independent CAD confirmation of exact defects. No automatic approval.'))
def ready38():
    assert PRIORAUDIT37.exists()
    _,rows=historical37()
    indices=[i for i,row in enumerate(rows)if row['goal']is not None]
    assert len(indices)==106
    labels=['truck-%02d'%rows[i]['goal']for i in indices]
    # Only the intended step and image offset reach the evaluator.
    return NS(book='build',ids=np.int32(indices),target=labels,signature=sha09(PRIORAUDIT37))
if __name__=='__main__':prior_summary37()
