"""Read-only post-evaluation failure counts; no tuning or new inference."""
from pathlib import Path
import json
import hashlib
import statistics

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    for name, digest in read(HERE/'predictions-frozen.json')['files'].items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest() == digest
    metrics = read(HERE/'comparison.json')['rows']
    predictions = {r['id']: r for r in read(HERE/'predictions.json')['rows']}
    result = {}
    for scope in ['previous64', 'fresh16_v48', 'all80']:
        rows = [r for r in metrics if scope == 'all80' or r['scope'] == scope]
        available = sum(r['best_proposal_iou'] >= .5 for r in rows)
        ranked = sum(r['v48']['top_iou'] >= .5 for r in rows)
        correct_scores = [max(predictions[r['id']]['v48_probabilities']) for r in rows
                          if r['v48']['top_iou'] >= .5]
        result[scope] = dict(
            count=len(rows), good_candidate_available=available,
            no_good_candidate=len(rows)-available,
            good_candidate_present_but_wrong_rank=available-ranked,
            correct_first_candidate=ranked,
            correct_first_candidate_rejected=sum(r['v48']['top_iou'] >= .5
                                                 and r['v48']['abstained'] for r in rows),
            accepted_correct=sum(r['v48']['iou'] >= .5 for r in rows),
            correct_first_score_median=statistics.median(correct_scores) if correct_scores else None,
            correct_first_score_range=[min(correct_scores), max(correct_scores)] if correct_scores else None,
        )
    output = dict(scopes=result, post_evaluation_diagnosis_only=True,
                  new_thresholds_fitted=False, model_changed=False,
                  interpretation='Candidate availability and correct rank are oracle diagnostic counts, not deployable results.')
    (HERE/'diagnosis.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps(output))


if __name__ == '__main__':
    main()
