"""Add original labelled long TRAINING segments only; keep v1 validation/test unchanged."""
from pathlib import Path
from collections import Counter
import hashlib,json,time
import torch
from PIL import ImageOps
from predict import av,encoder,preprocess

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'video_errors'

def sample_long(path,start,end):
    images=[];timestamps=[]
    with av.open(str(path),format='mov') as container:
        stream=container.streams.video[0];stream.thread_count=2
        origin=float((stream.start_time or 0)*stream.time_base)
        duration=float(stream.duration*stream.time_base)
        if start<0 or end>duration+.1:raise ValueError('annotation exceeds media bounds')
        for i in range(16):
            target=start+(end-start)*(i+.5)/16
            container.seek(int((target+origin)/stream.time_base),stream=stream,backward=True)
            for n,frame in enumerate(container.decode(stream)):
                if n>2000:raise ValueError('keyframe decode limit')
                stamp=float(frame.pts*stream.time_base)-origin
                if stamp>=target:
                    images.append(ImageOps.pad(frame.to_image().convert('RGB'),(224,224),color=(0,0,0)))
                    timestamps.append(stamp);break
            else:raise ValueError('missing target frame')
    assert len(images)==16
    return images,timestamps

def main():
    torch.set_num_threads(2);started=time.monotonic()
    protocol=ROOT/'protocol.json';lock=json.loads((ROOT/'protocol-lock.json').read_text())
    assert hashlib.sha256(protocol.read_bytes()).hexdigest()==lock['sha256']
    old=json.loads((OLD/'frame-records.json').read_text(encoding='utf-8'))
    split=json.loads((OLD/'split.json').read_text())
    old_features=torch.load(OLD/'features.pt',map_location='cpu',weights_only=True)
    assert old_features['record_ids']==[r['id'] for r in old]
    for row in old:row['data_version']='v1_short';row['source_root']='../video_errors'
    excluded=json.loads((OLD/'excluded.json').read_text(encoding='utf-8'))
    candidates=[r for r in excluded if split['group_assignment'][r['group_id']]=='train' and
        r['duration_seconds']>30 and r['instruction_index']>=0 and not set(r['source_labels'])&{2,5}]
    network=encoder().eval()
    weights=torch.load(ROOT.parent/'torch-cache/checkpoints/mobilenet_v3_small-047dcff4.pth',map_location='cpu',weights_only=True)
    network.load_state_dict({k:v for k,v in weights.items() if not k.startswith('classifier.')})
    additions=[];features=[];rejected=[]
    for row in candidates:
        folder=ROOT/'frames'/row['task_id']/row['video_id']/str(row['segment_index']);folder.mkdir(parents=True,exist_ok=True)
        cache=folder/'cache.pt'
        if cache.exists():saved=torch.load(cache,map_location='cpu',weights_only=True)
        else:
            try:images,stamps=sample_long(OLD/row['video_path'],row['start_seconds'],row['end_seconds'])
            except ValueError as exc:rejected.append({**row,'rejected_reason':str(exc)});continue
            paths=[];digests=[]
            for i,image in enumerate(images):
                path=folder/f'{i:02d}.png';image.save(path)
                paths.append(path.relative_to(ROOT).as_posix());digests.append(hashlib.sha256(image.tobytes()).hexdigest())
            with torch.inference_mode():feature=network(torch.stack([preprocess(im) for im in images])).clone()
            saved={'features':feature,'frame_timestamps_seconds':stamps,'frame_paths':paths,'pixel_sha256':digests}
            torch.save(saved,cache)
        additions.append({**row,'split':'train','data_version':'v2_additional_full_long_segment','source_root':'../video_errors',
                          'frame_timestamps_seconds':saved['frame_timestamps_seconds'],'frame_paths':saved['frame_paths'],'pixel_sha256':saved['pixel_sha256']})
        features.append(saved['features'])
        print(f'additional full segments {len(additions)}/{len(candidates)}, {time.monotonic()-started:.1f}s',flush=True)
    rows=old+additions;combined=torch.cat([old_features['features'],torch.stack(features)])
    groups={}
    for row in rows:groups.setdefault(row['group_id'],set()).add(row['split'])
    assert all(len(s)==1 for s in groups.values())
    train_hash={h for r in rows if r['split']=='train' for h in r['pixel_sha256']}
    assert all(h not in train_hash for r in rows if r['split']!='train' for h in r['pixel_sha256'])
    (ROOT/'records.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')
    torch.save({'features':combined,'record_ids':[r['id'] for r in rows]},ROOT/'features.pt')
    report={'original_records':len(old),'added_train_records':len(additions),'added_classes':dict(Counter(r['label'] for r in additions)),
            'split_class_counts':{s:dict(Counter(r['label'] for r in rows if r['split']==s)) for s in ['train','val','test']},
            'long_train_duration_range':[min(r['duration_seconds'] for r in additions),max(r['duration_seconds'] for r in additions)],
            'rejected_media':rejected,'protocol_sha256':lock['sha256'],'elapsed_seconds':time.monotonic()-started,
            'labels_changed':False,'validation_test_records_unchanged':True,'synthetic_training_data':False}
    (ROOT/'data-report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
