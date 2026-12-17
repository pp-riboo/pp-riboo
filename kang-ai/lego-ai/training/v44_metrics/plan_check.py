"""Validate the final schedule from the same standalone ZIP used for training."""
from archive import *
import argparse

def verify(d,plans):
    require(len(plans)==100,'Epoch count')
    from paired import verify_schedule,load_targets
    verify_schedule(d,plans,load_targets(d))
    stats=exposure(d,plans)
    for ids in plans:
        require(len(ids)%16==0 and len(ids)==len(set(ids)),'Batch sizing')
        rows=[d.rows[i] for i in ids]
        require(set(r['product_id'] for r in rows)==TRAIN,'Product split')
        require(not set(ids)-set(d.train),'Filtered sample returned')
        require(sum(r['product_id'] in OLD for r in rows)*4==len(rows),'Source weighting')
        require(set(Counter(r['reference_dir'] for r in rows).values())=={2},'Control pairing')
        require(set(Counter(r['stage'] for r in rows).values())=={2},'Duplicate stage')
        require(not {r['stage'] for r in rows[::2]}&{r['stage'] for r in rows[1::2]},'Rank overlap')
        for start in range(0,len(rows),16):
            for rank in (0,1):
                b=rows[start+rank:start+16:2]
                require(sum(r['binary_label']=='error' for r in b)==4,'Batch imbalance')
    require(set(stats['stage_visits'])==set(d.pool),'Eligible stage never sampled')
    return stats

def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--original',type=Path)
    a=p.parse_args()
    d=Data(a.folder,original=a.original)
    plans=schedule(d)
    report=verify(d,plans)
    a.out.mkdir(parents=True,exist_ok=True)
    write(a.out/'training_selection.json',dict(manifest=d.manifest,summary=d.selection,stages=d.audit))
    write(a.out/'training_exposure.json',report)
    d.close()
    print('[PLAN PASS]',report['percent'],report['pairs_per_epoch'],'pairs per epoch')
if __name__=='__main__':main()
