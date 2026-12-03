"""Make two actual held-out MP4 segments for API smoke checks, retaining cut provenance."""
from pathlib import Path
from fractions import Fraction
import hashlib,json
from predict import av

ROOT=Path(__file__).resolve().parent

def main():
    records=json.loads((ROOT/'frame-records.json').read_text(encoding='utf-8'))
    selected=[next(r for r in records if r['split']=='test' and r['label']==label) for label in [0,1]]
    out=ROOT/'smoke';out.mkdir(exist_ok=True);manifest=[]
    videos={r['path']:r for r in json.loads((ROOT/'video-manifest.json').read_text())}
    for row in selected:
        target=out/('normal.mp4' if row['label']==0 else 'mistake.mp4')
        times=[]
        with av.open(str(ROOT/row['video_path']),format='mov') as source,av.open(str(target),'w') as dest:
            src=source.streams.video[0];src.thread_count=2
            output=dest.add_stream('libx264',rate=30);output.width=src.width;output.height=src.height
            output.pix_fmt='yuv420p';output.options={'crf':'18','preset':'fast','threads':'2'}
            source.seek(int(row['start_seconds']/src.time_base),stream=src,backward=True)
            for frame in source.decode(src):
                stamp=float(frame.pts*src.time_base)
                if stamp<row['start_seconds']:continue
                if stamp>=row['end_seconds']:break
                times.append(stamp);frame.pts=len(times)-1;frame.time_base=Fraction(1,30)
                for packet in output.encode(frame):dest.mux(packet)
            for packet in output.encode():dest.mux(packet)
        manifest.append({'path':target.relative_to(ROOT).as_posix(),'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
            'source_record_id':row['id'],'source_video_path':row['video_path'],
            'source_video_sha256':videos[row['video_path']]['sha256'],'source_start_seconds':row['start_seconds'],
            'source_end_seconds':row['end_seconds'],'first_source_frame_seconds':times[0],'last_source_frame_seconds':times[-1],
            'frames_encoded':len(times),'clip_duration_seconds':len(times)/30,'context_id':row['context_id'],
            'label':row['label'],'source_labels':row['source_labels'],'source_caption':row['source_caption'],
            'split':'test','selection_rule':'First retained test record of each class, before viewing smoke predictions.',
            'transformation':'H264 CRF18, 30fps, original 1280x720, rebased timestamps, no audio.',
            'license':'CC-BY-SA-4.0','attribution':'EgoOops, Yuto Haneji et al., Kyoto University'})
        print(target.name,len(times),'frames',flush=True)
    (out/'provenance.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    (out/'manifest.json').write_text(json.dumps({'items':[{**row,'path':Path(row['path']).name} for row in manifest]},
        indent=2,ensure_ascii=False),encoding='utf-8')

if __name__=='__main__': main()
