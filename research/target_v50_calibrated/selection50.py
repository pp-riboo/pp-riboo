"""Tie-aware AP and complete calibration acceptance-set thresholds, CPU only."""


def top_choice_ap(records,scores):
    ranked=[];present=sum(r['present'] for r in records)
    for row,values in zip(records,scores):
        if values:
            i=max(range(len(values)),key=values.__getitem__)
            ranked.append((float(values[i]),bool(row['quality'][i]>=.5)))
        else:ranked.append((0.,False))
    ranked.sort(key=lambda x:-x[0]);positives=sum(y for _,y in ranked)
    ap=0.;seen=found=0;i=0
    while i<len(ranked):
        j=i+1
        while j<len(ranked) and ranked[j][0]==ranked[i][0]:j+=1
        group_positive=sum(y for _,y in ranked[i:j]);seen+=j-i;found+=group_positive
        ap+=(group_positive/max(1,positives))*(found/seen);i=j
    recall=positives/max(1,present)
    return dict(top_choice_ap=ap,raw_correct=positives,present_count=present,raw_recall=recall,selection_objective=ap*recall)


def calibration_gates(scores):
    values=sorted({max(row,default=0.) for row in scores})
    return [0.]+[(a+b)/2 for a,b in zip(values,values[1:])]+[1.000001]
