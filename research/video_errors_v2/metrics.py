"""Binary metrics; uncertainty never counts as a correct classification."""
from collections import Counter
import math

def evaluate(truth,probabilities,normal_threshold=.5,error_threshold=.5):
    truth=[int(y) for y in truth];probs=[[float(s) for s in p] for p in probabilities]
    pred=[int(p[1]>p[0]) for p in probs]
    cm=[[0,0],[0,0]]
    for y,p in zip(truth,pred):cm[y][p]+=1
    details={}
    for i,name in enumerate(['normal','mistake']):
        support=sum(cm[i]);count=sum(r[i] for r in cm);tp=cm[i][i]
        recall=tp/support if support else 0.;precision=tp/count if count else 0.
        details[name]={'support':support,'recall':recall,'precision':precision,
                       'f1':2*precision*recall/(precision+recall) if precision+recall else 0.}
    decisions=['normal_candidate' if p==0 and scores[0]>=normal_threshold else
               'suspected_error' if p==1 and scores[1]>=error_threshold else 'uncertain' for p,scores in zip(pred,probs)]
    n=sum(y==1 for y in truth);fa=sum(y==1 and d=='normal_candidate' for y,d in zip(truth,decisions))
    if n:
        z=1.95996398454;phat=fa/n;den=1+z*z/n
        center=(phat+z*z/(2*n))/den;half=z*math.sqrt(phat*(1-phat)/n+z*z/(4*n*n))/den
        interval=[max(0.,center-half),min(1.,center+half)]
    else:interval=None
    normal_count=sum(y==0 for y in truth)
    return {'samples':len(truth),'accuracy':sum(y==p for y,p in zip(truth,pred))/len(truth),
            'normal_false_alarm_count':cm[0][1],
            'normal_false_alarm_rate':cm[0][1]/normal_count if normal_count else None,
            'raw_error_recall':details['mistake']['recall'] if n else None,
            'balanced_accuracy':sum(v['recall'] for v in details.values())/2,
            'macro_f1':sum(v['f1'] for v in details.values())/2,'per_class':details,
            'confusion_matrix_rows_truth_columns_pred':cm,'raw_mistake_to_normal_count':cm[1][0],
            'raw_mistake_to_normal_rate':cm[1][0]/n if n else None,
            'normal_candidate_false_accept_count':fa,'normal_candidate_false_accept_rate':fa/n if n else None,
            'false_accept_wilson_95_interval_clipwise':interval,
            'coverage':sum(d!='uncertain' for d in decisions)/len(truth),'decision_counts':dict(Counter(decisions))},decisions

def thresholds(truth,probabilities):
    # Fixed policy: maximum validation coverage with zero normal-candidate errors;
    # >=3 true normal candidates. Error decisions need >=2 examples and >=80% precision.
    candidates=[i/100 for i in range(50,100)]+[.995,1.000001]
    selected=[1.000001,1.000001]
    best=[0,0]
    for threshold in candidates:
        for label in [0,1]:
            accepted=[i for i,p in enumerate(probabilities) if int(p[1]>p[0])==label and float(p[label])>=threshold]
            correct=sum(int(truth[i])==label for i in accepted)
            okay=(correct==len(accepted) and correct>=3) if label==0 else (len(accepted)>=2 and correct/len(accepted)>=.8)
            if okay and len(accepted)>best[label]:best[label]=len(accepted);selected[label]=threshold
    return selected
