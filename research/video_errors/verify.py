"""Independently recalculate held-out metrics and check actual video inference."""
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction
import hashlib,importlib.util,json,math,shutil,tempfile
import numpy as np

ROOT=Path(__file__).resolve().parent

def main():
    predictions=json.loads((ROOT/'results/predictions.json').read_text(encoding='utf-8'))
    results=json.loads((ROOT/'results/metrics.json').read_text(encoding='utf-8'))
    groups=defaultdict(set);hashes=defaultdict(set)
    training_contexts={r['context_id'] for r in predictions if r['split']=='train'}
    assert all(r['context_id'] in training_contexts for r in predictions)
    for r in predictions:
        groups[r['group_id']].add(r['split'])
        assert len(r['frame_timestamps_seconds'])==16
        assert all(r['start_seconds']<=t<=r['end_seconds']+.1 for t in r['frame_timestamps_seconds'])
        assert all(label not in [2,5] for label in r['source_labels'])
        for digest in r['pixel_sha256']: hashes[digest].add(r['split'])
    assert all(len(s)==1 for s in groups.values()) and all(len(s)==1 for s in hashes.values())
    actual={};test=[r for r in predictions if r['split']=='test']
    confusion=[[0,0],[0,0]]
    for r in test:confusion[r['label']][max(range(2),key=lambda c:r['scores'][c])]+=1
    f1=[];recall=[]
    for i in [0,1]:
        tp=confusion[i][i];total=sum(confusion[i]);count=sum(row[i] for row in confusion)
        rec=tp/total;prec=tp/count if count else 0.;recall.append(rec)
        f1.append(2*prec*rec/(prec+rec) if prec+rec else 0.)
    actual.update(macro_f1=sum(f1)/2,balanced_accuracy=sum(recall)/2,confusion_matrix=confusion,
                  coverage=sum(r['decision']!='uncertain' for r in test)/len(test),
                  normal_candidate_false_accept_count=sum(r['label']==1 and r['decision']=='normal_candidate' for r in test))
    for key in ['macro_f1','balanced_accuracy','coverage']:
        assert abs(actual[key]-results['metrics']['test'][key])<1e-10
    assert actual['normal_candidate_false_accept_count']==results['metrics']['test']['normal_candidate_false_accept_count']
    # Import as an arbitrary standalone module, matching the server registry.
    spec=importlib.util.spec_from_file_location('isolated_egooops_predict',ROOT/'predict.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    predictor=module.Predictor(ROOT/'results')
    assert set(predictor.manifest['context_ids'])==training_contexts
    compared=[]
    for row in [next(r for r in test if r['label']==label) for label in [0,1]]:
        response=predictor.predict_video(ROOT/row['video_path'],row['context_id'],row['start_seconds'],row['end_seconds'])
        difference=max(abs(a['score']-b) for a,b in zip(response['scores'],row['scores']))
        assert difference<1e-5 and response['can_advance'] is False and response['regions']==[]
        assert response['frames_used']==16 and isinstance(response['reason'],str)
        compared.append({'id':row['id'],'max_score_difference':difference,'decision':response['decision']})
    rejected={}
    sample=ROOT/test[0]['video_path']
    for name,path,context,start,end in [('unsupported_context',sample,'unknown/99',0.,1.),
                                       ('overlong_full_video',sample,test[0]['context_id'],0.,None)]:
        try:predictor.predict_video(path,context,start,end)
        except ValueError:rejected[name]=True
        else:raise AssertionError(f'{name} accepted')
    with tempfile.TemporaryDirectory(dir=ROOT,prefix='verify-') as temp:
        folder=Path(temp);bad=folder/'bad.mp4';bad.write_bytes(b'This is not an MP4 file.')
        try:predictor.predict_video(bad,test[0]['context_id'])
        except ValueError:rejected['invalid_media']=True
        else:raise AssertionError('invalid media accepted')
        manifest=json.loads((ROOT/'results/manifest.json').read_text(encoding='utf-8'))
        shutil.copyfile(ROOT/'results'/manifest['checkpoint'],folder/manifest['checkpoint'])
        manifest['checkpoint_sha256']='0'*64
        (folder/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
        try:module.Predictor(folder)
        except ValueError:rejected['tampered_digest']=True
        else:raise AssertionError('tampered digest accepted')
        # Synthetic codec regression fixture ONLY; never part of training/evaluation records.
        shifted=folder/'shifted-pts-unit-fixture.mp4'
        with module.av.open(str(shifted),'w') as container:
            stream=container.add_stream('libx264',rate=30);stream.width=32;stream.height=32;stream.pix_fmt='yuv420p'
            stream.options={'crf':'10','threads':'2'}
            for i in range(30):
                frame=module.av.VideoFrame.from_ndarray(np.full((32,32,3),i*8,dtype=np.uint8),format='rgb24')
                frame.pts=150+i;frame.time_base=Fraction(1,30)
                for packet in stream.encode(frame):container.mux(packet)
            for packet in stream.encode():container.mux(packet)
        with module.av.open(str(shifted)) as container:
            stream=container.streams.video[0];offset=float(stream.start_time*stream.time_base)
            assert abs(offset-5)<.05
        frames,stamps=module.decode_frames(shifted)
        assert len(frames)==16 and all(0<=t<=1 for t in stamps)
        assert len({hashlib.sha256(im.tobytes()).hexdigest() for im in frames})==16
        rejected['shifted_pts_normalized']=True
    output={'passed':True,'video_disjoint':True,'participant_disjoint_verified':False,
            'all_evaluation_contexts_present_in_training_after_media_filter':True,'training_context_count':len(training_contexts),
            'cross_split_pixel_duplicates':0,'records':len(predictions),'test_recomputed':actual,
            'actual_video_inference_comparisons':compared,'invalid_inputs_rejected':rejected,
            'approval_eligible':False,'checkpoint_sha256':predictor.manifest['checkpoint_sha256']}
    (ROOT/'results/verification.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps(output,indent=2))

if __name__=='__main__':main()
