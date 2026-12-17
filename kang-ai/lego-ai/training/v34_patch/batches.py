"""Ordered, bounded decoding within this process. A single ZIP index serves all epochs."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from torch.utils.data import default_collate

def loader(ds,a,order=None):
    indices=iter(range(len(ds)) if order is None else order)
    def batch():
        buf=[]
        for i in indices:
            buf.append(i)
            if len(buf)==a.batch_size:
                yield buf
                buf=[]
        if buf:yield buf
    def read(ids):
        return default_collate([ds[i] for i in ids])
    if not a.workers:
        for ids in batch():yield read(ids)
        return
    pending=deque()
    with ThreadPoolExecutor(max_workers=a.workers,thread_name_prefix='decode') as pool:
        for ids in batch():
            pending.append(pool.submit(read,ids))
            if len(pending)>=a.workers+2:
                yield pending.popleft().result()
        while pending:yield pending.popleft().result()
