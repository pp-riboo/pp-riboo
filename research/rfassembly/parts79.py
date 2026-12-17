"""Keep the first view invariant when supplementing it with a second view or a recheck."""
from inspect47 import frames47,analyze47,validate47,after41

def stable_parts(e,files,stage,scope,search,part):
    validate47(stage,scope,search,part)
    if tuple(files)==('first',):
        return analyze47(e,files,stage,scope,search,part,include_reference=True)
    # Also reject a different encoding of the same image in any two slots.
    frames47(files)
    result=analyze47(e,{'first':files['first']},stage,scope,search,part,include_reference=True)
    checked=result['first']
    target=result['focus']
    def single(key):
        return analyze47(e,{'first':files[key]},stage,scope,False,target,include_reference=True)['first']
    if 'angle'in files:
        other=result['angle']=single('angle')
        a,b=checked.get('suggested'),other.get('suggested')
        if a and b:result['views']='SAME_SITE_REVIEW'if a==b else'DISAGREE'
        else:result['views']='ONE_VIEW_ONLY'if a or b else'UNRESOLVED'
        if target is None and b:target=b;checked=other
    if 'again'in files:
        after=result['again']=single('again')
        tag=after41(checked,after)
        if result.get('views')=='DISAGREE':tag='REVIEW_DISAGREEMENT'
        elif tag=='SIGNAL_CLEARED_ONLY' and after['status']!='NO_ALERT':tag='POSITION_UNVERIFIED'
        result['recheck']=tag
    result['focus']=target
    return result
