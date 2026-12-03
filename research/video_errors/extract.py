"""Extract actual RGB frames and frozen features, preserving original timestamps."""
from pathlib import Path
from collections import defaultdict
import hashlib,json,time
import torch
from predict import encoder,decode_frames,preprocess,av

ROOT=Path(__file__).resolve().parent

def main():
    torch.set_num_threads(2)
    source_rows=json.loads((ROOT/'records.json').read_text(encoding='utf-8'))
    # Keep the precommitted group assignments; reject annotation/media mismatch
    # using a fixed timestamp rule before fitting any model, for all splits equally.
    rows=[];media_excluded=[];durations={}
    for row in source_rows:
        if row['video_path'] not in durations:
            with av.open(str(ROOT/row['video_path'])) as container:
                stream=container.streams.video[0]
                durations[row['video_path']]=float(stream.duration*stream.time_base)
        duration=durations[row['video_path']]
        if row['end_seconds']>duration+.1:
            media_excluded.append({**row,'actual_video_duration':duration,'reason':'annotation_end_exceeds_video_by_more_than_0.1sec'})
        else: rows.append(row)
    (ROOT/'media-excluded.json').write_text(json.dumps(media_excluded,indent=2),encoding='utf-8')
    network=encoder()
    weights=torch.load(ROOT.parent/'torch-cache/checkpoints/mobilenet_v3_small-047dcff4.pth',map_location='cpu',weights_only=True)
    weights={k:v for k,v in weights.items() if not k.startswith('classifier.')}
    network.load_state_dict(weights);network.eval()
    feature_list=[];hash_groups=defaultdict(set);started=time.monotonic()
    frames_root=ROOT/'frames';frames_root.mkdir(exist_ok=True)
    for i,row in enumerate(rows):
        folder=frames_root/row['task_id']/row['video_id']/str(row['segment_index'])
        folder.mkdir(parents=True,exist_ok=True)
        cache=folder/'cache.pt'
        if cache.exists():
            saved=torch.load(cache,map_location='cpu',weights_only=True)
            row.update(saved['frame_info']);feature_list.append(saved['features'])
            for digest in row['pixel_sha256']:hash_groups[digest].add(row['split'])
            continue
        frames,times=decode_frames(ROOT/row['video_path'],row['start_seconds'],row['end_seconds'])
        paths=[];digests=[]
        for j,frame in enumerate(frames):
            target=folder/f'{j:02d}.png';frame.save(target)
            paths.append(target.relative_to(ROOT).as_posix())
            digest=hashlib.sha256(frame.tobytes()).hexdigest();digests.append(digest);hash_groups[digest].add(row['split'])
        row.update(frame_paths=paths,frame_timestamps_seconds=times,pixel_sha256=digests)
        with torch.inference_mode(): features=network(torch.stack([preprocess(im) for im in frames])).clone()
        feature_list.append(features)
        torch.save({'features':features,'frame_info':{k:row[k] for k in ['frame_paths','frame_timestamps_seconds','pixel_sha256']}},cache)
        if i%10==0: print(f'frames/features {i+1}/{len(rows)} {time.monotonic()-started:.1f}s',flush=True)
    cross=[h for h,s in hash_groups.items() if len(s)>1]
    if cross: raise RuntimeError(f'Cross-split exact frame duplicates: {len(cross)}; investigate before training')
    torch.save({'features':torch.stack(feature_list),'record_ids':[r['id'] for r in rows]},ROOT/'features.pt')
    (ROOT/'frame-records.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')
    (ROOT/'extraction.json').write_text(json.dumps({'segments':len(rows),'sampled_frames':len(rows)*16,
        'unique_pixel_hashes':len(hash_groups),'cross_split_exact_duplicates':len(cross),'media_excluded':len(media_excluded),
        'elapsed_seconds':time.monotonic()-started},indent=2))

if __name__=='__main__': main()
