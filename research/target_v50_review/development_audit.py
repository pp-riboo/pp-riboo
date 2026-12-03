"""Post-freeze descriptive audit; never selects or changes model or thresholds."""
from pathlib import Path
import argparse
import hashlib
import json
import statistics

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def highest(scores):
    return max(range(len(scores)), key=scores.__getitem__) if scores else None


def summarize(rows, gate):
    result = dict(requests=len(rows), present=sum(r['present'] for r in rows),
                  absent=sum(not r['present'] for r in rows),
                  good_proposal_available=sum(max(r['quality'], default=0) >= .5 for r in rows),
                  candidate_mean=statistics.mean([len(r['quality']) for r in rows]) if rows else 0.)
    for key, field in [('v49_context_raw', 'parent_context_scores'), ('v50_raw', 'scores')]:
        indexes = [highest(r[field]) for r in rows]
        result[key] = dict(correct=sum(i is not None and r['quality'][i] >= .5
                                      for r, i in zip(rows, indexes)),
                           mean_selected_iou=statistics.mean([0 if i is None else r['quality'][i]
                                                              for r, i in zip(rows, indexes)]) if rows else 0.)
    choices = [highest(r['scores']) for r in rows]
    accepted = [(i if i is not None and r['scores'][i] >= gate else None)
                for r, i in zip(rows, choices)]
    result['v50_final'] = dict(
        correct=sum(i is not None and r['quality'][i] >= .5 for r, i in zip(rows, accepted)),
        wrong=sum(i is not None and r['quality'][i] < .5 for r, i in zip(rows, accepted)),
        absent_wrong=sum(i is not None and not r['present'] for r, i in zip(rows, accepted)),
        abstained=sum(i is None for i in accepted), gate=gate)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate', choices=['target_v50', 'target_v50_calibrated'], default='target_v50_calibrated')
    args = parser.parse_args()
    model = HERE.parent/args.candidate
    lock = read(model/'frozen.json')
    assert sha(model/'development-rows.json') == lock['development_rows_sha256']
    assert sha(model/'model.pt') == lock['model_sha256']
    rows = read(model/'development-rows.json')
    gate = lock['policy']['gate']
    summary = {}
    for role, records in rows.items():
        assert role in ['selection', 'calibration']
        assert all(r['role'] == role and len(r['scores']) == len(r['parent_context_scores']) == len(r['quality'])
                   for r in records)
        summary[role] = dict(all=summarize(records, gate),
            by_kind={kind: summarize([r for r in records if r['kind'] == kind], gate)
                     for kind in sorted({r['kind'] for r in records})})
    result = dict(summary=summary, source_freeze_sha256=sha(model/'frozen.json'),
                  candidate=args.candidate,
                  comparison='same actual proposals, old context-query rank vs newly trained query/head rank',
                  parent_final_fallback_measured=False, threshold_changed=False,
                  training_or_selection_performed=False, test_data_read=False)
    (HERE/f'development-audit-{args.candidate}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({role: result['summary'][role]['all'] for role in summary}))


if __name__ == '__main__':
    main()
